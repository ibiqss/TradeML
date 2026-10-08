"""Prepare registered rolling-raw H96 SHORT signals from captured inputs.

This adapter fits only the purged rolling models owned by
``registered_short_signal_generator``. It never loads or reproduces frozen
production models and does not execute or approve a trial.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from types import MappingProxyType
from typing import Any, Mapping

import pandas as pd

from analysis.strategy_factory.registered_long_input_adapter import (
    _captured_entry,
    _find_ref,
    _json_payload,
    _prepare_registered_market_frames,
    _registered_market_scope,
    RegisteredMarketFrames,
)
from analysis.strategy_factory.registered_short_signal_generator import (
    BASE_FEATURES,
    MIN_CALIBRATION_ROWS,
    MIN_TRAIN_ROWS,
    TRAIN_LOOKBACK_BARS,
    CALIBRATION_BARS,
    MODEL_PARAMETERS,
    MODEL_SEED,
    generate_registered_short_signals,
)
from analysis.strategy_factory.registered_trial_inputs import RegisteredTrialInputs
from research.strategies.identities import SYMBOLS


TIMEFRAME = "1h"
SHORT_CANDIDATE_VERSION = "short_h96_rolling_raw_v1"
SHORT_CANDIDATE_REGIMES = MappingProxyType({
    ("SHORT_CAUSAL_RANKER_SIDEWAYS_H96", SHORT_CANDIDATE_VERSION): "SIDEWAYS_LOWVOL",
    ("SHORT_CAUSAL_RANKER_TRANSITION_H96", SHORT_CANDIDATE_VERSION): "TRANSITION",
})
SHORT_ENGINE_CONFIG = MappingProxyType({
    "side": "SHORT",
    "delay": 0,
    "horizon": 96,
    "exit_mode": "next_open",
    "cost_bps": 20.0,
})
SHORT_CANDIDATE_SEMANTICS = MappingProxyType({
    "side": "SHORT",
    "entry": "next_open",
    "entry_fill": "open[t+1]",
    "exit": "next_open_after_h96",
    "exit_fill": "open[t+97]",
    "horizon_bars": 96,
    "stop": "none",
    "signal_model": "rolling_raw_refit",
})
_OHLCV_COLUMNS = ("open", "high", "low", "close", "volume")
_QUANTILE_SOURCE_KIND = "short_signal_source"
_QUANTILE_SOURCE_PATH = (
    "analysis/reports/regime_mechanism_ls_730d_219d_v1_short_causal_ranker.json"
)


@dataclass(frozen=True)
class RegisteredShortInputs:
    """Exact-scope engine frames with source, fold, and availability lineage."""

    engine_frames: Mapping[str, pd.DataFrame]
    input_hashes: Mapping[str, str]
    point_in_time_status: str
    context_point_in_time: Mapping[str, str]
    decision_at: Mapping[str, pd.Series]
    observed_available_at: Mapping[str, pd.Series]
    context_source_clocks: Mapping[str, Mapping[str, pd.DataFrame]]
    peer_basket_returns_24: Mapping[str, pd.Series]
    relative_strength_24: Mapping[str, pd.Series]
    candidate_id: str
    candidate_version: str
    regime_id: str
    quantiles: Mapping[str, float]
    embargo_bars: int
    rolling_evidence: tuple[Mapping[str, Any], ...]
    engine_config: Mapping[str, Any]
    registration_evidence: Mapping[str, Any]


def _quantile_source_ref(refs: list[Mapping[str, Any]]) -> Mapping[str, Any]:
    for reference in refs:
        kind = str(reference.get("input_kind", "")).lower()
        path = str(reference.get("path", "")).replace("\\", "/").lower()
        if reference.get("role") != "code" and (
            "feature_guard" in kind or "feature_guard" in path
        ):
            raise ValueError("registered SHORT explicitly rejects feature_guard blueprint/input")
        if kind == "short_signal_recipe":
            raise ValueError("registered SHORT requires the canonical captured H96 source, not a recipe input")
    reference = _find_ref(
        refs,
        input_kind=_QUANTILE_SOURCE_KIND,
        required=False,
        adapter="SHORT",
    )
    matches = [reference] if reference is not None else []
    if len(matches) != 1:
        raise ValueError(
            "registered SHORT requires the canonical captured H96 quantile source"
        )
    if matches[0].get("symbol") is not None:
        raise ValueError("registered SHORT quantile source must be symbol independent")
    actual_path = str(matches[0].get("path", "")).replace("\\", "/")
    if actual_path != _QUANTILE_SOURCE_PATH:
        raise ValueError("registered SHORT quantiles must come from the exact canonical H96 source path")
    return matches[0]


def _canonical_source_mechanism(
    payload: Mapping[str, Any],
    *,
    regime_id: str,
) -> Mapping[str, Any]:
    """Select only the exact H96 canonical report result for this regime."""

    if (
        payload.get("schema_version") != "short_70k_causal_ranker_v1"
        or payload.get("report") != "SHORT_70K_CAUSAL_RANKER"
        or payload.get("side_scope") != "SHORT_ONLY"
        or payload.get("symbols") != list(SYMBOLS)
    ):
        raise ValueError("registered SHORT source identity is not the canonical H96 SHORT report")
    experiment_id = f"short_70k_causal_ranker_{regime_id}_96"
    validations = payload.get("canonical_validation")
    if not isinstance(validations, list):
        raise ValueError("registered SHORT canonical H96 source lacks canonical_validation")
    matches = [
        item for item in validations
        if isinstance(item, Mapping)
        and isinstance(item.get("spec"), Mapping)
        and item["spec"].get("experiment_id") == experiment_id
    ]
    if len(matches) != 1:
        raise ValueError(
            f"registered SHORT source must contain exactly one {experiment_id} result"
        )
    spec = matches[0]["spec"]
    profile = spec.get("execution_profile")
    exit_spec = spec.get("exit_spec")
    if (
        spec.get("candidate_id") != "SHORT_70K_CAUSAL_RANKER"
        or spec.get("candidate_version") != "short_70k_causal_ranker_v1"
        or spec.get("side") != "SHORT"
        or spec.get("timeframe") != "1h"
        or spec.get("regime_id") != regime_id
        or spec.get("symbols") != list(SYMBOLS)
        or not isinstance(profile, Mapping)
        or profile.get("horizon_bars") != 96
        or profile.get("entry_latency_bars") != 0
        or not isinstance(exit_spec, Mapping)
        or exit_spec.get("horizon_bars") != 96
        or exit_spec.get("stop_atr_mult") is not None
        or exit_spec.get("target_rr") is not None
    ):
        raise ValueError("registered SHORT source H96 spec identity mismatch")
    mechanism = matches[0].get("mechanism_research")
    if not isinstance(mechanism, Mapping):
        raise ValueError("registered SHORT source lacks H96 mechanism metadata")
    if mechanism.get("regime") != regime_id or mechanism.get("horizon_bars") != 96:
        raise ValueError("registered SHORT source regime or horizon mismatch")
    return mechanism


def _preregistered_quantiles(
    payload: Mapping[str, Any],
    *,
    regime_id: str,
) -> dict[str, float]:
    recipe = _canonical_source_mechanism(payload, regime_id=regime_id)
    selected = recipe.get("selected_by_symbol")
    if not isinstance(selected, Mapping) or set(selected) != set(SYMBOLS):
        raise ValueError("registered SHORT source must provide exact BTC/ETH/SOL quantiles")
    quantiles: dict[str, float] = {}
    for symbol in SYMBOLS:
        item = selected[symbol]
        value = item.get("quantile") if isinstance(item, Mapping) else None
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"registered SHORT {symbol} quantile must be a finite number in (0, 1)")
        quantile = float(value)
        if not math.isfinite(quantile) or not 0.0 < quantile < 1.0:
            raise ValueError(f"registered SHORT {symbol} quantile must be a finite number in (0, 1)")
        quantiles[symbol] = quantile
    return quantiles


def _registered_embargo(plan: Mapping[str, Any]) -> int:
    split = plan.get("split")
    value = split.get("embargo_bars") if isinstance(split, Mapping) else None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("registered SHORT requires a non-negative preregistered split.embargo_bars")
    return value


def _generator_frames(market: RegisteredMarketFrames, regime_id: str) -> dict[str, pd.DataFrame]:
    # End the rolling schedule exactly at the registered exclusive boundary.
    # Pre-scope history remains available for rolling training/calibration.
    common_start = max(frame.index[0] for frame in market.raw_frames.values())
    generator_index = pd.date_range(
        common_start,
        market.scope_end,
        freq=TIMEFRAME,
        inclusive="left",
    )
    if generator_index.empty or not market.expected_scope.isin(generator_index).all():
        raise ValueError("registered SHORT shared market history does not cover its exact scope")

    frames: dict[str, pd.DataFrame] = {}
    for symbol in SYMBOLS:
        frame = market.raw_frames[symbol]
        regime_table = frame.attrs.get("_contract_regime_table")
        if not isinstance(regime_table, pd.DataFrame) or "regime_id" not in regime_table:
            raise ValueError(f"registered SHORT {symbol} regime classification is unavailable")
        if not frame.index.is_unique or not frame.index.is_monotonic_increasing:
            raise ValueError(f"registered SHORT {symbol} market clock is duplicate or unordered")
        selected = frame.reindex(generator_index).copy()
        if selected.index.hasnans or selected["close"].isna().any():
            raise ValueError(f"registered SHORT {symbol} market history has an hourly gap")
        selected["regime_id"] = regime_table["regime_id"].reindex(generator_index)
        selected.attrs = {}
        frames[symbol] = selected
    return frames


def _registered_final_inference_policy(plan: Mapping[str, Any]) -> str:
    policy = plan.get("execution", {}).get("rolling_final_inference_policy", "require_complete")
    if policy not in {"require_complete", "score_observed_prefix"}:
        raise ValueError("registered SHORT final inference policy is unsupported")
    return policy


def _validate_signal_outputs(
    outputs: Mapping[str, pd.DataFrame],
    evidence: Any,
    *,
    expected_index: pd.DatetimeIndex,
    regime_id: str,
    embargo_bars: int,
    quantiles: Mapping[str, float],
    final_inference_policy: str = "require_complete",
) -> tuple[dict[str, pd.DataFrame], tuple[Mapping[str, Any], ...]]:
    if not isinstance(outputs, Mapping) or set(outputs) != set(SYMBOLS):
        raise ValueError("registered SHORT generator did not return exactly the registered symbols")
    evidence = validate_registered_short_rolling_evidence(
        evidence,
        expected_index=expected_index,
        regime_id=regime_id,
        embargo_bars=embargo_bars,
        quantiles=quantiles,
        final_inference_policy=final_inference_policy,
    )

    clipped: dict[str, pd.DataFrame] = {}
    for symbol in SYMBOLS:
        output = outputs[symbol]
        if not isinstance(output, pd.DataFrame) or "setup" not in output.columns:
            raise ValueError(f"registered SHORT {symbol} generator frame is malformed")
        if not output.index.is_unique or not output.index.is_monotonic_increasing:
            raise ValueError(f"registered SHORT {symbol} generated clock is duplicate or unordered")
        if output.index.tz is None or str(output.index.tz) != "UTC":
            raise ValueError(f"registered SHORT {symbol} generated clock must use UTC")
        if not expected_index.isin(output.index).all():
            raise ValueError(f"registered SHORT {symbol} generated frame does not cover the registered scope")
        scope_frame = output.reindex(expected_index).copy()
        setup = scope_frame["setup"]
        if setup.isna().any():
            raise ValueError(f"registered SHORT {symbol} setup is missing for a scope candle")
        if not pd.api.types.is_bool_dtype(setup.dtype):
            raise ValueError(f"registered SHORT {symbol} setup must be boolean per candle")
        if "context_available" not in scope_frame.columns:
            scope_frame["context_available"] = True
        context_available = scope_frame["context_available"]
        if (
            not pd.api.types.is_bool_dtype(context_available.dtype)
            or context_available.isna().any()
            or (setup.astype(bool) & ~context_available.astype(bool)).any()
        ):
            raise ValueError(
                f"registered SHORT {symbol} context availability mask is malformed or permits an unavailable setup"
            )
        clipped[symbol] = scope_frame

    first_inference = min(
        pd.Timestamp(item["inference_interval"]["start"]) for item in evidence
    )
    warmup_index = expected_index[expected_index < first_inference]
    for symbol in SYMBOLS:
        warmup_setup = clipped[symbol]["setup"].reindex(warmup_index)
        if warmup_setup.astype(bool).any():
            raise ValueError(
                f"registered SHORT {symbol} emitted setup before its first fitted inference fold"
            )

    scoped_evidence: list[Mapping[str, Any]] = []
    for item in evidence:
        symbol = item["symbol"]
        interval = item["inference_interval"]
        interval_start = pd.Timestamp(interval["start"])
        interval_end = pd.Timestamp(interval["end_exclusive"])
        scoped_index = expected_index[
            (expected_index >= interval_start) & (expected_index < interval_end)
        ]
        scoped_setup = outputs[symbol]["setup"].reindex(scoped_index)
        bound = dict(item)
        bound["registered_scope_rows"] = int(len(scoped_index))
        bound["registered_scope_setup_rows"] = int(scoped_setup.astype(bool).sum())
        scoped_evidence.append(bound)
    return clipped, tuple(scoped_evidence)


def _utc_hour(value: Any, *, field: str) -> pd.Timestamp:
    try:
        stamp = pd.Timestamp(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"registered SHORT rolling evidence has invalid {field}") from exc
    if (
        pd.isna(stamp)
        or stamp.tzinfo is None
        or stamp.utcoffset() is None
        or stamp.utcoffset().total_seconds() != 0
        or stamp != stamp.floor("h")
    ):
        raise ValueError(f"registered SHORT rolling evidence {field} must be a UTC hour")
    return stamp.tz_convert("UTC")


def validate_registered_short_rolling_evidence(
    evidence: Any,
    *,
    expected_index: pd.DatetimeIndex,
    regime_id: str,
    embargo_bars: int,
    quantiles: Mapping[str, float],
    final_inference_policy: str = "require_complete",
) -> list[Mapping[str, Any]]:
    """Validate fold provenance, explicit model warm-up, and full inference coverage.

    The registered scope may include the raw model warm-up prefix. That prefix
    has no model-backed signal and must remain explicitly all-false; inference
    folds must cover the remainder of the scope without gaps through its end.
    """
    if not isinstance(evidence, (list, tuple)) or not evidence or any(
        not isinstance(item, Mapping) for item in evidence
    ):
        raise ValueError("registered SHORT generator returned malformed rolling evidence")
    if final_inference_policy not in {"require_complete", "score_observed_prefix"}:
        raise ValueError("registered SHORT final inference policy is unsupported")
    if (
        not isinstance(expected_index, pd.DatetimeIndex)
        or expected_index.empty
        or expected_index.tz is None
        or str(expected_index.tz) != "UTC"
        or not expected_index.is_unique
        or not expected_index.is_monotonic_increasing
    ):
        raise ValueError("registered SHORT rolling evidence requires an ordered UTC scope")

    by_symbol: dict[
        str,
        list[
            tuple[
                int,
                pd.Timestamp,
                pd.Timestamp,
                pd.Timestamp,
                pd.Timestamp,
                pd.Timestamp,
                pd.Timestamp,
            ]
        ],
    ] = {
        symbol: [] for symbol in SYMBOLS
    }
    fold_configs: dict[str, set[tuple[int, int, int, int]]] = {
        symbol: set() for symbol in SYMBOLS
    }
    seen_folds: set[tuple[str, int]] = set()
    required_fixed = {
        "horizon_bars": 96,
        "label_available_after_bars": 97,
        "round_trip_cost_bps": 20.0,
        "embargo_bars": embargo_bars,
        "minimum_train_rows": MIN_TRAIN_ROWS,
        "minimum_calibration_rows": MIN_CALIBRATION_ROWS,
        "model": "HistGradientBoostingRegressor",
        "model_parameters": dict(MODEL_PARAMETERS),
        "seed": MODEL_SEED,
        "feature_columns": list(BASE_FEATURES) + [
            "close_ema24_gap", "ema24_ema96_gap", "range_ratio"
        ],
        "threshold_operator": "gte",
        "threshold_tie_policy": "include_all_scores_equal_to_threshold",
    }
    for item in evidence:
        symbol = item.get("symbol")
        fixed = item.get("fixed_parameters")
        fold = item.get("fold")
        threshold = item.get("threshold")
        if (
            item.get("regime_id") != regime_id
            or symbol not in SYMBOLS
            or item.get("quantile") != quantiles.get(symbol)
            or not isinstance(fixed, Mapping)
            or any(fixed.get(key) != value for key, value in required_fixed.items())
            or fixed.get("final_inference_policy", "require_complete") != final_inference_policy
            or type(fold) is not int
            or fold <= 0
            or (symbol, fold) in seen_folds
            or isinstance(threshold, bool)
            or not isinstance(threshold, (int, float))
            or not math.isfinite(float(threshold))
        ):
            raise ValueError("registered SHORT rolling evidence does not match the preregistered configuration")
        for key in ("train_lookback_bars", "calibration_bars", "inference_bars", "step_bars"):
            if type(fixed.get(key)) is not int or fixed[key] <= 0:
                raise ValueError("registered SHORT rolling evidence is missing its fixed fold configuration")
        if fixed["step_bars"] != fixed["inference_bars"]:
            raise ValueError("registered SHORT rolling evidence inference schedule has a gap/overlap")

        training = item.get("training_interval")
        calibration = item.get("calibration_interval")
        inference = item.get("inference_interval")
        if not all(isinstance(value, Mapping) for value in (training, calibration, inference)):
            raise ValueError("registered SHORT rolling evidence is missing fit/calibration/inference intervals")
        train_start = _utc_hour(training.get("start"), field="training start")
        train_end = _utc_hour(training.get("end_exclusive"), field="training end")
        calibration_start = _utc_hour(calibration.get("start"), field="calibration start")
        calibration_end = _utc_hour(calibration.get("end_exclusive"), field="calibration end")
        inference_start = _utc_hour(inference.get("start"), field="inference start")
        inference_end = _utc_hour(inference.get("end_exclusive"), field="inference end")
        fit_cutoff = _utc_hour(item.get("fit_cutoff"), field="fit cutoff")
        max_available = _utc_hour(
            item.get("training_max_label_available_at"), field="maximum label availability"
        )
        max_available_embargoed = _utc_hour(
            item.get("training_max_label_available_at_plus_embargo"),
            field="maximum label availability plus embargo",
        )
        if not (
            train_start < train_end == fit_cutoff == calibration_start
            and calibration_start < calibration_end == inference_start < inference_end
            and max_available_embargoed
            == max_available + pd.Timedelta(hours=embargo_bars)
            and max_available <= max_available_embargoed < fit_cutoff
        ):
            raise ValueError("registered SHORT rolling evidence has inconsistent purged fold chronology")
        if (
            calibration_end - calibration_start
            != pd.Timedelta(hours=fixed["calibration_bars"])
            or inference_end - inference_start
            != pd.Timedelta(hours=fixed["inference_bars"])
            or train_end - train_start != pd.Timedelta(hours=fixed["train_lookback_bars"])
            or train_start
            != calibration_start - pd.Timedelta(hours=fixed["train_lookback_bars"])
        ):
            raise ValueError("registered SHORT rolling evidence intervals disagree with fixed fold configuration")
        train_rows = item.get("training_rows")
        calibration_regime_rows = calibration.get("regime_rows")
        calibration_rows = calibration.get("rows")
        calibration_missing_rows = calibration.get("feature_missing_regime_rows")
        regime_rows = inference.get("regime_rows")
        feature_rows = inference.get("feature_rows")
        feature_unavailable_rows = inference.get("feature_unavailable_rows", 0)
        setup_rows = inference.get("setup_rows")
        if final_inference_policy == "score_observed_prefix":
            observed_end = _utc_hour(inference.get("observed_end_exclusive"), field="observed inference end")
            expected_end = min(inference_end, expected_index[-1] + pd.Timedelta(hours=1))
            observed_rows = inference.get("observed_rows")
            if (
                observed_end != expected_end
                or type(observed_rows) is not int
                or observed_rows != int((observed_end - inference_start) / pd.Timedelta(hours=1))
                or observed_rows <= 0
                or type(inference.get("partial")) is not bool
                or inference["partial"] != (observed_end < inference_end)
                or type(regime_rows) is not int
                or regime_rows > observed_rows
            ):
                raise ValueError("registered SHORT observed inference prefix is inconsistent with scope")
        if (
            any(type(value) is not int or value < 0 for value in
                (train_rows, calibration_regime_rows, calibration_rows,
                 calibration_missing_rows, regime_rows, feature_rows,
                 feature_unavailable_rows, setup_rows))
            or train_rows < fixed["minimum_train_rows"]
            or train_rows > fixed["train_lookback_bars"]
            or calibration_regime_rows > fixed["calibration_bars"]
            or calibration_rows < fixed["minimum_calibration_rows"]
            or calibration_rows + calibration_missing_rows != calibration_regime_rows
            or regime_rows > fixed["inference_bars"]
            or feature_rows + feature_unavailable_rows != regime_rows
            or setup_rows > feature_rows
            or item.get("calibration_label_uses") != "none"
        ):
            raise ValueError("registered SHORT rolling evidence has invalid fold row counts")
        seen_folds.add((symbol, fold))
        fold_configs[symbol].add((
            fixed["train_lookback_bars"],
            fixed["calibration_bars"],
            fixed["inference_bars"],
            fixed["step_bars"],
        ))
        by_symbol[symbol].append((
            fold,
            train_start,
            train_end,
            calibration_start,
            calibration_end,
            inference_start,
            inference_end,
        ))

    scope_start = expected_index[0]
    scope_end = expected_index[-1] + pd.Timedelta(hours=1)
    if any(len(configs) != 1 for configs in fold_configs.values()) or len(
        {next(iter(configs)) for configs in fold_configs.values() if configs}
    ) != 1:
        raise ValueError("registered SHORT rolling fold configuration is not fixed across folds/symbols")
    for symbol, intervals in by_symbol.items():
        if not intervals:
            raise ValueError("registered SHORT rolling evidence does not cover every registered symbol")
        intervals.sort(key=lambda row: row[0])
        if [row[0] for row in intervals] != list(range(1, len(intervals) + 1)):
            raise ValueError("registered SHORT rolling evidence fold sequence is incomplete")
        if intervals[0][1] > scope_start:
            raise ValueError(
                f"registered SHORT {symbol} first training interval starts after registered scope"
            )
        if any(left[6] != right[5] for left, right in zip(intervals, intervals[1:])):
            raise ValueError("registered SHORT rolling evidence inference schedule has a gap/overlap")
        if intervals[-1][6] < scope_end:
            raise ValueError(
                f"registered SHORT {symbol} inference evidence does not cover the registered scope"
            )
    reference_schedule = [
        row for row in sorted(by_symbol[SYMBOLS[0]])
    ]
    if any(
        [row for row in sorted(by_symbol[symbol])] != reference_schedule
        for symbol in SYMBOLS[1:]
    ):
        raise ValueError("registered SHORT rolling folds are not synchronized across symbols")
    return [dict(item) for item in evidence]


def prepare_registered_short_inputs(
    plan: Mapping[str, Any],
    inputs: RegisteredTrialInputs,
) -> RegisteredShortInputs:
    """Build rolling-raw SHORT engine frames from exact registered bytes."""
    return _prepare_registered_short_inputs(plan, inputs, prefix_replay=False)


def prepare_registered_short_prefix_inputs(
    plan: Mapping[str, Any],
    inputs: RegisteredTrialInputs,
) -> RegisteredShortInputs:
    """Replay observed prefixes, including the explicit no-model warm-up.

    This does not create fold evidence or authorize an undersized native trial.
    Normal execution continues to require real fitted inference coverage.
    """
    return _prepare_registered_short_inputs(plan, inputs, prefix_replay=True)


def _prepare_registered_short_inputs(
    plan: Mapping[str, Any],
    inputs: RegisteredTrialInputs,
    *,
    prefix_replay: bool,
) -> RegisteredShortInputs:

    if not isinstance(plan, Mapping) or not isinstance(inputs, RegisteredTrialInputs):
        raise TypeError("registered SHORT preparation requires a plan and RegisteredTrialInputs")
    if plan.get("seed") != MODEL_SEED:
        raise ValueError("registered SHORT plan seed must equal the fixed raw-model seed")
    candidate_id = plan.get("candidate_id")
    candidate_version = plan.get("candidate_version")
    identity = (candidate_id, candidate_version)
    regime_id = SHORT_CANDIDATE_REGIMES.get(identity)
    if regime_id is None:
        raise ValueError("registered SHORT adapter candidate/version identity mismatch")

    market_scope = _registered_market_scope(plan, inputs, adapter="SHORT")
    declared_regimes = plan["scope"].get("regimes")
    if not isinstance(declared_regimes, list) or declared_regimes != [regime_id]:
        raise ValueError("registered SHORT scope regime does not match its candidate identity")
    refs = market_scope.refs
    source_ref = _quantile_source_ref(refs)
    source_payload = _json_payload(inputs, source_ref, "quantile source", adapter="SHORT")
    quantiles = _preregistered_quantiles(
        source_payload,
        regime_id=regime_id,
    )
    embargo_bars = _registered_embargo(plan)
    final_inference_policy = _registered_final_inference_policy(plan)
    if prefix_replay and final_inference_policy != "score_observed_prefix":
        raise ValueError("CAPABILITY_REQUIRED: SHORT causal prefix replay requires preregistered score_observed_prefix")
    market = _prepare_registered_market_frames(inputs, market_scope)
    generator_frames = _generator_frames(market, regime_id)
    # Before the first complete training + calibration interval, the same
    # production strategy has no fitted model and emits no setup. Rebuild the
    # raw/context frames above; never borrow a future fitted model or a full-run
    # mask. Only causality replay may represent this zero-fold prefix.
    if prefix_replay and len(next(iter(generator_frames.values()))) <= TRAIN_LOOKBACK_BARS + CALIBRATION_BARS:
        clipped = {symbol: frame.reindex(market.expected_scope).copy()
                   for symbol, frame in generator_frames.items()}
        for frame in clipped.values():
            frame["setup"] = False
        rolling_evidence = ()
    else:
        generated, evidence = generate_registered_short_signals(
            generator_frames,
            regime_id=regime_id,
            quantiles=quantiles,
            embargo_bars=embargo_bars,
            **({"final_inference_policy": final_inference_policy}
               if final_inference_policy != "require_complete" else {}),
        )
        clipped, rolling_evidence = _validate_signal_outputs(
            generated,
            evidence,
            expected_index=market.expected_scope,
            regime_id=regime_id,
            embargo_bars=embargo_bars,
            quantiles=quantiles,
            final_inference_policy=final_inference_policy,
        )

    engine_frames: dict[str, pd.DataFrame] = {}
    for symbol in SYMBOLS:
        value = clipped[symbol].loc[:, list(_OHLCV_COLUMNS)].copy()
        regime_mask = generator_frames[symbol]["regime_id"].reindex(market.expected_scope).eq(regime_id)
        setup = clipped[symbol]["setup"].astype(bool) & regime_mask
        source_context_available = generator_frames[symbol][
            "context_available"
        ].reindex(market.expected_scope).astype(bool)
        if (setup & ~source_context_available).any():
            raise ValueError(
                f"registered SHORT {symbol} generator emitted a signal on unavailable context"
            )
        generated_context_available = clipped[symbol][
            "context_available"
        ].astype(bool)
        # Preserve the full boolean signal mask through the execution boundary;
        # Backtrader accepts bools and the decision-trace validator requires
        # an unambiguous True/False per registered candle.
        value["setup"] = setup.astype(bool)
        value["context_available"] = generated_context_available & source_context_available
        value["oi6"] = 0.0
        value["shock"] = 0.0
        value.attrs = {}
        if not value.index.equals(market.expected_scope) or len(value) != len(market.expected_scope):
            raise ValueError(f"registered SHORT {symbol} engine frame differs from registered scope")
        engine_frames[symbol] = value

    input_hashes = dict(market.input_hashes)
    source_hash = _captured_entry(inputs, source_ref, "SHORT").sha256
    input_hashes[source_ref["input_kind"]] = source_hash
    registration_evidence = {
        "candidate_id": candidate_id,
        "candidate_version": candidate_version,
        "candidate_semantics": dict(SHORT_CANDIDATE_SEMANTICS),
        "regime_id": regime_id,
        "scope": {
            "timeframe": TIMEFRAME,
            "start": market.scope_start.isoformat(),
            "end_exclusive": market.scope_end.isoformat(),
            "rows_per_symbol": len(market.expected_scope),
        },
        "quantile_source": {
            "path": _QUANTILE_SOURCE_PATH,
            "sha256": source_hash,
            "input_kind": source_ref["input_kind"],
        },
        "input_hashes": dict(input_hashes),
        "quantiles": dict(quantiles),
        "split": {"embargo_bars": embargo_bars},
        "generator_config": {
            "horizon_bars": 96,
            "label_available_after_bars": 97,
            "round_trip_cost_bps": 20.0,
            "embargo_bars": embargo_bars,
            "fit_policy": "purged_rolling_refit",
            **({"final_inference_policy": final_inference_policy}
               if final_inference_policy != "require_complete" else {}),
        },
        "engine_config": dict(SHORT_ENGINE_CONFIG),
    }
    return RegisteredShortInputs(
        engine_frames=engine_frames,
        input_hashes=input_hashes,
        point_in_time_status="NOT_VALIDATED",
        context_point_in_time=market.context_point_in_time,
        decision_at=market.decision_at,
        observed_available_at=market.observed_available_at,
        context_source_clocks=market.context_source_clocks,
        peer_basket_returns_24=market.peer_basket_returns_24,
        relative_strength_24=market.relative_strength_24,
        candidate_id=candidate_id,
        candidate_version=candidate_version,
        regime_id=regime_id,
        quantiles=quantiles,
        embargo_bars=embargo_bars,
        rolling_evidence=rolling_evidence,
        engine_config=dict(SHORT_ENGINE_CONFIG),
        registration_evidence=registration_evidence,
    )


__all__ = [
    "RegisteredShortInputs",
    "SHORT_CANDIDATE_REGIMES",
    "SHORT_CANDIDATE_SEMANTICS",
    "SHORT_CANDIDATE_VERSION",
    "SHORT_ENGINE_CONFIG",
    "prepare_registered_short_inputs",
    "prepare_registered_short_prefix_inputs",
]
