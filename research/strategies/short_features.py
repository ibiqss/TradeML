"""H96 ranker inputs, separate from the legacy ranker search command."""
from __future__ import annotations
import numpy as np
import pandas as pd

BASE_FEATURES = (
    "return24", "range_position48", "close_location", "rvol20", "shock_ratio",
    "atr_rank_240", "compression_ratio96", "efficiency_96", "flow_delta",
    "flow_z48", "delta_ratio", "oi_pct_6", "oi_pct_24", "funding_z_48",
    "relative_strength_24", "peer_basket_return_24", "large_delta_ratio_50k",
    "large_sell_p95_240", "atr_pct", "z48", "range", "range20_mean",
)


def _features(frame: pd.DataFrame) -> pd.DataFrame:
    value = pd.DataFrame(index=frame.index)
    for name in BASE_FEATURES:
        value[name] = pd.to_numeric(frame.get(name, np.nan), errors="coerce")
    close = pd.to_numeric(frame["close"], errors="coerce")
    value["close_ema24_gap"] = close / pd.to_numeric(frame["ema24"], errors="coerce") - 1.0
    value["ema24_ema96_gap"] = pd.to_numeric(frame["ema24"], errors="coerce") / pd.to_numeric(frame["ema96"], errors="coerce") - 1.0
    value["range_ratio"] = value["range"] / value["range20_mean"].replace(0.0, np.nan)
    return value.replace([np.inf, -np.inf], np.nan)
