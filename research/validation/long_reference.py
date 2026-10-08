"""Independent frozen LONG equations on independently reconstructed raw fields.

This module must not import production feature builders, signal rules, trade
ledgers or runtime strategy implementations. The caller verifies source bytes
and supplies the pinned recipe and raw-reference frames.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def generate_reference_long_signal_masks(frames, source_payload, gates_payload):
    if set(frames) != {"BTC", "ETH", "SOL"}:
        raise ValueError("LONG oracle requires the exact-three market scope")
    choices = source_payload["results"][0]["mechanism_research"]["choices"]
    start = pd.Timestamp(source_payload["scope"]["scope_start"])
    if start.tzinfo is None:
        raise ValueError("LONG oracle recipe scope requires an aware clock")
    gates = gates_payload["results"][0]["gates"]
    masks = {}
    for symbol, frame in frames.items():
        choice = choices[symbol]
        config, rule = choice["base_config"], choice["rule"]
        if (config["candle"], config["vol"], config["context"]) != ("mild_upper_failure", "expansion", "none"):
            raise ValueError("CAPABILITY_REQUIRED: independent LONG recipe is unsupported")
        close, opn, high, low = (pd.to_numeric(frame[key], errors="coerce") for key in ("close", "open", "high", "low"))
        ema = pd.to_numeric(frame["ema24"], errors="coerce")
        upper = (high - pd.concat([opn, close], axis=1).max(axis=1)) / (high - low).replace(0.0, np.nan)
        fields = {
            "range": frame["range_position48"], "ret24": frame["return24"],
            "close_ema": close / ema - 1.0, "slope": ema / ema.shift(12) - 1.0,
            "flow": frame["flow_delta"], "rvol": frame["rvol20"],
            "peer": frame["peer_basket_return_24"], "relative": frame["relative_strength_24"],
            "loc": frame["close_location"], "upper": upper,
            "oi6": frame["oi_pct_6"], "oi24": frame["oi_pct_24"],
            "funding_z": frame["funding_z_48"], "flow_z": frame["flow_z48"],
            "shock": frame["shock_ratio"], "atr_rank": frame["atr_rank_240"],
            "compression": frame["compression_ratio96"],
        }
        mask = pd.Series(True, index=frame.index, dtype=bool)
        for feature, threshold in (("range", "range_floor"), ("ret24", "ret_floor"), ("slope", "slope_floor"),
                                   ("flow", "flow_floor"), ("rvol", "rvol_floor"), ("peer", "peer_floor")):
            mask &= fields[feature] >= float(config[threshold])
        if config["ema_gate"]:
            mask &= fields["close_ema"] > 0.0
        mask &= (upper >= 0.25) | (fields["loc"] <= 0.75)
        mask &= (fields["atr_rank"] >= 0.65) | (fields["shock"] >= 1.20)
        for horizon in (6, 12, 24, 36, 48, 72, 96, 120, 168):
            fields[f"return{horizon}"] = close.pct_change(horizon, fill_method=None)
        fields["prior_range48"] = fields["range"].shift(int(rule.get("prior_shift", 3)))
        allowed_bounds = {
            "return48_max", "return72_max", "return96_max", "prior_range48_max",
            *{f"{key}_{bound}" for key in ("return24", "return36", "return120", "return168", "flow_z", "oi6", "oi24",
                                           "funding_z", "relative", "atr_rank", "shock", "compression", "rvol")
              for bound in ("min", "max")},
        }
        if set(rule) - allowed_bounds - {"name", "prior_shift"}:
            raise ValueError("CAPABILITY_REQUIRED: independent LONG rule bounds are unsupported")
        for key in allowed_bounds:
            threshold = rule.get(key)
            if threshold is None:
                continue
            field, bound = key.rsplit("_", 1)
            values = pd.to_numeric(fields[field], errors="coerce")
            mask &= np.isfinite(values) & (values >= float(threshold) if bound == "min" else values <= float(threshold))
        mask &= frame.index >= start
        for gate in gates:
            if gate["scope"] not in {"ALL", "BTC", "ETH", "SOL"} or gate["mode"] not in {"and", "or"}:
                raise ValueError("LONG oracle exclusion scope/mode is invalid")
            if gate["scope"] not in {symbol, "ALL"}:
                continue
            parts = []
            for condition in gate["conditions"]:
                key = str(condition["feature"]).removeprefix("signal_")
                if key not in fields or condition["operator"] not in {"ge", "le"}:
                    raise ValueError("CAPABILITY_REQUIRED: independent LONG exclusion is unsupported")
                values = pd.to_numeric(fields[key], errors="coerce")
                threshold = float(condition["threshold"])
                # Unavailable exclusion context does not satisfy a condition.
                # Do not turn it into a blanket signal veto as the old diagnostic did.
                parts.append(np.isfinite(values) & (values >= threshold if condition["operator"] == "ge" else values <= threshold))
            if not parts:
                raise ValueError("LONG oracle exclusion has no conditions")
            excluded = parts[0]
            for part in parts[1:]:
                excluded = excluded & part if gate["mode"] == "and" else excluded | part
            mask &= ~excluded
        masks[symbol] = mask.fillna(False).astype(bool)
    return masks
