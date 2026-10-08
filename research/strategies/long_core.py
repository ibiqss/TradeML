"""Frozen LONG equations, not a search/lab or acceptance system.

Mechanically extracted from the historical recipe implementation. Constants,
thresholds, horizon and exit policies are not changed by this separation.
"""
from __future__ import annotations
from typing import Any
import math
from numbers import Real
import numpy as np
import pandas as pd
from research.strategies.identities import SYMBOLS

def _features(frame: pd.DataFrame) -> dict[str, pd.Series]:
    high = pd.to_numeric(frame["high"], errors="coerce")
    low = pd.to_numeric(frame["low"], errors="coerce")
    opn = pd.to_numeric(frame["open"], errors="coerce")
    close = pd.to_numeric(frame["close"], errors="coerce")
    rng = (high - low).replace(0.0, np.nan)
    body = (close - opn).abs() / rng
    upper = high - pd.concat([opn, close], axis=1).max(axis=1)
    lower = pd.concat([opn, close], axis=1).min(axis=1) - low
    slope = pd.to_numeric(frame["ema24"], errors="coerce") / pd.to_numeric(frame["ema24"], errors="coerce").shift(12) - 1.0
    features = {
        "range": pd.to_numeric(frame["range_position48"], errors="coerce"),
        "ret24": pd.to_numeric(frame["return24"], errors="coerce"),
        "close_ema": close / pd.to_numeric(frame["ema24"], errors="coerce") - 1.0,
        "slope": slope,
        "flow": pd.to_numeric(frame["flow_delta"], errors="coerce"),
        "flow_z": pd.to_numeric(frame.get("flow_z48"), errors="coerce"),
        "rvol": pd.to_numeric(frame["rvol20"], errors="coerce"),
        "peer": pd.to_numeric(frame["peer_basket_return_24"], errors="coerce"),
        "relative": pd.to_numeric(frame["relative_strength_24"], errors="coerce"),
        "oi6": pd.to_numeric(frame["oi_pct_6"], errors="coerce"),
        "oi24": pd.to_numeric(frame["oi_pct_24"], errors="coerce"),
        "funding_z": pd.to_numeric(frame["funding_z_48"], errors="coerce"),
        "shock": pd.to_numeric(frame["shock_ratio"], errors="coerce"),
        "atr_rank": pd.to_numeric(frame["atr_rank_240"], errors="coerce"),
        "compression": pd.to_numeric(frame["compression_ratio96"], errors="coerce"),
        "loc": pd.to_numeric(frame["close_location"], errors="coerce"),
        "upper": pd.to_numeric(upper / rng, errors="coerce"),
        "lower": pd.to_numeric(lower / rng, errors="coerce"),
        "body": pd.to_numeric(body, errors="coerce"),
    }
    return features


def _finite_threshold(value, label):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(float(value)):
        raise ValueError(f"LONG recipe {label} must be a finite numeric threshold")


def _validate_base_config(config):
    if not isinstance(config, dict):
        raise ValueError("LONG recipe base_config must be an object")
    thresholds = {"range_floor", "ret_floor", "slope_floor", "flow_floor", "rvol_floor", "peer_floor"}
    required = thresholds | {"ema_gate", "candle", "vol", "context"}
    if not required <= set(config) or set(config) - required - {"family"}:
        raise ValueError("CAPABILITY_REQUIRED: unsupported LONG base_config fields")
    for name in thresholds:
        _finite_threshold(config[name], name)
    if type(config["ema_gate"]) is not bool:
        raise ValueError("LONG recipe ema_gate must be boolean")
    allowed = {
        "candle": {"none", "mild_upper_failure", "upper_failure", "rejection", "balanced_rejection",
                   "lower_wick", "two_sided_wick", "positive_body", "close_high", "close_low"},
        "vol": {"none", "atr_high", "atr_extreme", "shock", "shock_extreme", "expansion", "compression"},
        "context": {"none", "oi_nonnegative", "oi_contracting", "oi24_nonnegative", "flow_z_positive",
                    "flow_z_strong", "funding_negative", "funding_positive", "relative_leader", "relative_laggard"},
    }
    for name, vocabulary in allowed.items():
        if not isinstance(config[name], str) or config[name] not in vocabulary:
            raise ValueError(f"CAPABILITY_REQUIRED: unsupported LONG {name}")


def validate_long_recipe(source_payload, gates_payload):
    """Reject unsupported semantics before any feature computation or trial."""
    try:
        choices = source_payload["results"][0]["mechanism_research"]["choices"]
        scope_start = pd.Timestamp(source_payload["scope"]["scope_start"])
        gates = gates_payload["results"][0]["gates"]
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise ValueError("LONG recipe has a malformed source/gates structure") from exc
    if pd.isna(scope_start) or scope_start.tzinfo is None:
        raise ValueError("LONG recipe scope_start must be an aware timestamp")
    if not isinstance(choices, dict) or set(choices) != set(SYMBOLS):
        raise ValueError("LONG recipe requires exact-three symbol choices")
    bounds = {"return48_max", "return72_max", "return96_max", "prior_range48_max"} | {
        f"{key}_{side}" for key in ("return24", "return36", "return120", "return168", "flow_z", "oi6", "oi24",
                                    "funding_z", "relative", "atr_rank", "shock", "compression", "rvol")
        for side in ("min", "max")
    }
    for symbol, choice in choices.items():
        if not isinstance(choice, dict) or not {"base_config", "rule"} <= set(choice):
            raise ValueError(f"LONG recipe {symbol} choice is malformed")
        _validate_base_config(choice["base_config"])
        rule = choice["rule"]
        if not isinstance(rule, dict) or set(rule) - bounds - {"name", "prior_shift"}:
            raise ValueError("CAPABILITY_REQUIRED: unsupported LONG rule bounds")
        shift = rule.get("prior_shift", 3)
        if type(shift) is not int or shift < 0:
            raise ValueError("LONG recipe prior_shift must be a non-negative integer")
        for name in bounds & set(rule):
            if rule[name] is not None:
                _finite_threshold(rule[name], name)
    if not isinstance(gates, list):
        raise ValueError("LONG recipe gates must be a list")
    features = {"range", "ret24", "close_ema", "slope", "flow", "flow_z", "rvol", "peer", "relative", "oi6", "oi24",
                "funding_z", "shock", "atr_rank", "compression", "loc", "upper", "lower", "body", "close", "open",
                "return6", "return12"}
    for gate in gates:
        if not isinstance(gate, dict) or not {"scope", "mode", "conditions"} <= set(gate):
            raise ValueError("LONG recipe exclusion gate is malformed")
        if not isinstance(gate["scope"], str) or gate["scope"] not in {*SYMBOLS, "ALL"}:
            raise ValueError("CAPABILITY_REQUIRED: unsupported LONG exclusion scope")
        if not isinstance(gate["mode"], str) or gate["mode"] not in {"and", "or"}:
            raise ValueError("CAPABILITY_REQUIRED: unsupported LONG exclusion mode")
        if not isinstance(gate["conditions"], list) or not gate["conditions"]:
            raise ValueError("LONG recipe exclusion must contain conditions")
        for condition in gate["conditions"]:
            if not isinstance(condition, dict) or not {"feature", "operator", "threshold"} <= set(condition):
                raise ValueError("LONG recipe exclusion condition is malformed")
            if set(condition) - {"feature", "operator", "threshold", "quantile"}:
                raise ValueError("CAPABILITY_REQUIRED: unsupported LONG exclusion condition fields")
            feature, operator = condition["feature"], condition["operator"]
            if not isinstance(feature, str) or feature.removeprefix("signal_") not in features:
                raise ValueError("CAPABILITY_REQUIRED: unsupported LONG exclusion feature")
            if not isinstance(operator, str) or operator not in {"ge", "le"}:
                raise ValueError("CAPABILITY_REQUIRED: unsupported LONG exclusion operator")
            _finite_threshold(condition["threshold"], "exclusion threshold")


def _mask_from_config(frame: pd.DataFrame, config: dict[str, Any]) -> pd.Series:
    _validate_base_config(config)
    x = _features(frame)
    mask = (
        (x["range"] >= float(config["range_floor"]))
        & (x["ret24"] >= float(config["ret_floor"]))
        & (x["close_ema"] > 0.0 if config["ema_gate"] else pd.Series(True, index=frame.index))
        & (x["slope"] >= float(config["slope_floor"]))
        & (x["flow"] >= float(config["flow_floor"]))
        & (x["rvol"] >= float(config["rvol_floor"]))
        & (x["peer"] >= float(config["peer_floor"]))
    )
    candle = config["candle"]
    if candle == "mild_upper_failure":
        mask &= (x["upper"] >= 0.25) | (x["loc"] <= 0.75)
    elif candle == "upper_failure":
        mask &= (x["upper"] >= 0.35) | (x["loc"] <= 0.65)
    elif candle == "rejection":
        mask &= (x["upper"] >= 0.45) | (x["loc"] < 0.50)
    elif candle == "balanced_rejection":
        mask &= x["loc"].between(0.45, 0.75) & (x["upper"] >= 0.25)
    elif candle == "lower_wick":
        mask &= (x["lower"] >= 0.20) & (x["loc"] >= 0.45)
    elif candle == "two_sided_wick":
        mask &= (x["lower"] >= 0.10) & (x["upper"] >= 0.20)
    elif candle == "positive_body":
        mask &= (pd.to_numeric(frame["close"], errors="coerce") > pd.to_numeric(frame["open"], errors="coerce")) & (x["loc"] >= 0.55)
    elif candle == "close_high":
        mask &= x["loc"] >= 0.75
    elif candle == "close_low":
        mask &= x["loc"] <= 0.55
    vol = config["vol"]
    if vol == "atr_high":
        mask &= x["atr_rank"] >= 0.65
    elif vol == "atr_extreme":
        mask &= x["atr_rank"] >= 0.80
    elif vol == "shock":
        mask &= x["shock"] >= 1.20
    elif vol == "shock_extreme":
        mask &= x["shock"] >= 1.50
    elif vol == "expansion":
        mask &= (x["atr_rank"] >= 0.65) | (x["shock"] >= 1.20)
    elif vol == "compression":
        mask &= x["compression"] <= 0.90
    context = config["context"]
    if context == "oi_nonnegative":
        mask &= x["oi6"] >= 0.0
    elif context == "oi_contracting":
        mask &= x["oi6"] <= 0.0
    elif context == "oi24_nonnegative":
        mask &= x["oi24"] >= 0.0
    elif context == "flow_z_positive":
        mask &= x["flow_z"] >= 0.0
    elif context == "flow_z_strong":
        mask &= x["flow_z"] >= 0.50
    elif context == "funding_negative":
        mask &= x["funding_z"] <= 0.0
    elif context == "funding_positive":
        mask &= x["funding_z"] >= 0.0
    elif context == "relative_leader":
        mask &= x["relative"] >= 0.0
    elif context == "relative_laggard":
        mask &= x["relative"] <= 0.0
    return mask.fillna(False).astype(bool)


def _feature_arrays(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    """Compute arrays from this exact view; never trust inherited frame attrs."""
    arrays = {key: value.to_numpy(dtype=float, na_value=np.nan) for key, value in _features(frame).items()}
    arrays["close"] = pd.to_numeric(frame["close"], errors="coerce").to_numpy(dtype=float)
    arrays["open"] = pd.to_numeric(frame["open"], errors="coerce").to_numpy(dtype=float)
    return arrays


def _temporal_arrays(frame: pd.DataFrame, shift: int) -> dict[str, np.ndarray]:
    close = pd.to_numeric(frame["close"], errors="coerce")
    return {
        "return48": close.pct_change(48).to_numpy(dtype=float),
        "return72": close.pct_change(72).to_numpy(dtype=float),
        "return96": close.pct_change(96).to_numpy(dtype=float),
        "prior_range48": pd.to_numeric(frame["range_position48"], errors="coerce").shift(int(shift)).to_numpy(dtype=float),
    }


def _apply_rule(base: np.ndarray, values: dict[str, np.ndarray], rule: dict[str, Any]) -> np.ndarray:
    mask = base.copy()
    for key in ("return48", "return72", "return96"):
        cap = rule.get(f"{key}_max")
        if cap is not None:
            mask &= np.isfinite(values[key]) & (values[key] <= float(cap))
    cap = rule.get("prior_range48_max")
    if cap is not None:
        mask &= np.isfinite(values["prior_range48"]) & (values["prior_range48"] <= float(cap))
    return mask


def _choice_masks(frames: dict[str, pd.DataFrame], source: dict[str, Any]) -> dict[str, np.ndarray]:
    """Reconstruct the rank-1 signal mask from its recorded mechanism choices."""

    choices = source["results"][0]["mechanism_research"]["choices"]
    masks: dict[str, np.ndarray] = {}
    scope_start = pd.Timestamp(source["scope"]["scope_start"])
    for symbol in SYMBOLS:
        frame = frames[symbol]
        choice = choices[symbol]
        base = _mask_from_config(frame, choice["base_config"]).to_numpy(dtype=bool)
        rule = dict(choice["rule"])
        base = _apply_rule(base, _temporal_arrays(frame, int(rule.get("prior_shift", 3))), rule)
        # The exact search's feature separator applies the recorded temporal
        # rule and any feature bounds.  Rank 1 has no extra bounds beyond its
        # temporal rule, but retaining this operation keeps lineage explicit.
        arrays = _feature_arrays(frame)
        # ``_feature_arrays`` uses the alpha-layer names (ret24), whereas the
        # temporal separator rules use the explicit return horizons below.
        close = pd.to_numeric(frame["close"], errors="coerce")
        arrays = dict(arrays)
        arrays.update({
            "return24": close.pct_change(24).to_numpy(dtype=float),
            "return36": close.pct_change(36).to_numpy(dtype=float),
            "return120": close.pct_change(120).to_numpy(dtype=float),
            "return168": close.pct_change(168).to_numpy(dtype=float),
        })
        for key in ("return24", "return36", "return120", "return168"):
            for side in ("min", "max"):
                value = rule.get(f"{key}_{side}")
                if value is not None and key in arrays:
                    base &= np.isfinite(arrays[key]) & ((arrays[key] >= float(value)) if side == "min" else (arrays[key] <= float(value)))
        for key in ("flow_z", "oi6", "oi24", "funding_z", "relative", "atr_rank", "shock", "compression", "rvol"):
            for side in ("min", "max"):
                value = rule.get(f"{key}_{side}")
                if value is not None and key in arrays:
                    base &= np.isfinite(arrays[key]) & ((arrays[key] >= float(value)) if side == "min" else (arrays[key] <= float(value)))
        base &= np.asarray(frame.index >= scope_start)
        masks[symbol] = base
    return masks


def _cond(arrays: dict[str, np.ndarray], item: dict[str, Any]) -> np.ndarray:
    if item["operator"] not in {"ge", "le"}:
        raise ValueError("CAPABILITY_REQUIRED: unsupported LONG exclusion operator")
    key = str(item["feature"]).removeprefix("signal_")
    values = arrays[key]
    finite = np.isfinite(values)
    if item["operator"] == "ge":
        return finite & (values >= float(item["threshold"]))
    return finite & (values <= float(item["threshold"]))


def _apply(masks: dict[str, np.ndarray], arrays: dict[str, dict[str, np.ndarray]], candidate: dict[str, Any]) -> None:
    if candidate["mode"] not in {"and", "or"}:
        raise ValueError("CAPABILITY_REQUIRED: unsupported LONG exclusion mode")
    scope = str(candidate["scope"])
    targets = SYMBOLS if scope == "ALL" else (scope,)
    for symbol in targets:
        parts = [_cond(arrays[symbol], item) for item in candidate["conditions"]]
        excluded = parts[0]
        for part in parts[1:]:
            excluded = excluded & part if candidate["mode"] == "and" else excluded | part
        masks[symbol] &= ~excluded


def _arrays(frames: dict[str, pd.DataFrame]) -> dict[str, dict[str, np.ndarray]]:
    out: dict[str, dict[str, np.ndarray]] = {}
    for symbol in SYMBOLS:
        values = dict(_feature_arrays(frames[symbol]))
        close = pd.to_numeric(frames[symbol]["close"], errors="coerce")
        values["return6"] = close.pct_change(6).to_numpy(dtype=float)
        values["return12"] = close.pct_change(12).to_numpy(dtype=float)
        out[symbol] = values
    return out


def prepare_long_frames(raw, *, source_payload, gates_payload, start, end, signal_start=None):
    """Prepare engine inputs from an explicit pinned recipe; never read a path."""
    validate_long_recipe(source_payload, gates_payload)
    source, gates = source_payload, gates_payload
    start_at, end_at = pd.Timestamp(start), pd.Timestamp(end)
    signal_start_at = None if signal_start is None else pd.Timestamp(signal_start)
    masks = _choice_masks(raw, source)
    arrays = _arrays(raw)
    for gate in gates["results"][0]["gates"]:
        _apply(masks, arrays, gate)
    frames = {}
    for symbol, frame in raw.items():
        value = frame[["open","high","low","close","volume"]].copy()
        value["setup"] = np.asarray(masks[symbol], dtype=float)
        # The frozen extension gate treats non-finite context as "condition
        # unavailable".  Backtrader requires numeric feed columns, so encode
        # unavailable OI/shock values as a neutral zero that cannot satisfy
        # the positive extension thresholds.  Do not forward-fill or invent
        # an observation across a data gap.
        for name in ("oi6", "shock"):
            series = pd.Series(arrays[symbol][name], index=frame.index, dtype="float64")
            value[name] = series.replace([np.inf, -np.inf], np.nan).fillna(0.0)
        if signal_start_at is not None:
            value.loc[value.index < signal_start_at, "setup"] = 0.0
        frames[symbol] = value.loc[start_at:end_at].copy()
    return frames
