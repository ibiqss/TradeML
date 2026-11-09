"""One rule per market condition (plan analysis/reports/regime_cell_20261109/PLAN_regime_cell.md).
Each rule takes the daily frame of research_eval (column `cell` = BTC trend x volatility label known at the decision) and returns -1 / 0 / +1."""
from __future__ import annotations

import numpy as np
import pandas as pd

HIGH = 0.80


def _side(d, on, side):
    return pd.Series(np.where(on, side, 0.0), index=d.index)


def cell_up_hv(d):
    return _side(d, (d["cell"] == "UP/HIVOL") & (d["P_r72z"] >= HIGH) & (d["P_volume"] >= HIGH), 1.0)


def cell_up_lv(d):
    return _side(d, (d["cell"] == "UP/LOVOL") & (d["P_taker"] >= HIGH), 1.0)


def cell_dn_hv(d):
    return _side(d, (d["cell"] == "DOWN/HIVOL") & (d["r24"] / d["sig"] >= 1.0), -1.0)


def cell_dn_lv(d):
    return _side(d, (d["cell"] == "DOWN/LOVOL") & (d["P_oi"] >= HIGH) & (d["funding"] > 0), -1.0)


def cell_rg_lv(d):
    in_cell = d["cell"] == "RANGE/LOVOL"
    return pd.Series(np.where(in_cell & (d["pos30"] >= 0.8), -1.0, np.where(in_cell & (d["pos30"] <= 0.2), 1.0, 0.0)), index=d.index)


def cell_rg_hv(d):
    move = d["r24"] / d["sig"]
    return (-np.sign(d["r24"])).where((d["cell"] == "RANGE/HIVOL") & (move.abs() >= 2.0), 0.0).fillna(0.0)
