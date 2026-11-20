import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import f1_size_side as fs  # noqa: E402


def test_apply_mult_only_on_mask():
    w = pd.Series([1.0, -0.5, 1.0])
    mask = pd.Series([True, True, False])
    assert fs.apply_mult(w, mask, 0.0).tolist() == [0.0, 0.0, 1.0]
    assert fs.apply_mult(w, mask, 0.5).tolist() == [0.5, -0.25, 1.0]


def test_expanding_pct_low_uses_past_only():
    x = pd.Series(list(np.arange(200.0)) + [-5.0, 500.0, np.nan])
    low = fs.expanding_pct_low(x, q=0.08, mn=180)
    assert not low.iloc[:180].any()  # warm-up
    assert low.iloc[200] and not low.iloc[201] and not low.iloc[202]
