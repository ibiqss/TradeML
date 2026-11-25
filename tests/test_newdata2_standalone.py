import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import newdata2_standalone as ns  # noqa: E402


def test_position_follow_and_contrarian():
    z = pd.Series([2.0, 0.3, -1.2, np.nan, 1.0])
    assert ns.position(z, 1, 1.0).tolist() == [1.0, 0.0, -1.0, 0.0, 1.0]
    assert ns.position(z, -1, 1.0).tolist() == [-1.0, 0.0, 1.0, 0.0, -1.0]


def test_directions_fixed_by_plan():
    assert ns.DIRECTION == dict(CFTC_AM=1, CFTC_LEV=-1, HL_FUND=-1, HL_SPREAD=-1, OC_FEES=1, OC_TX=1, OC_ADDR=1, CM_OI=-1, CM_TAKER=1)
    assert ns.EDGES == (0.5, 1.0, 1.5)


def test_bh():
    q = ns.bh([0.01, 0.04, 0.5])
    assert np.allclose(q, [0.03, 0.06, 0.5])
