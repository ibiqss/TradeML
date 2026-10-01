# -*- coding: utf-8 -*-

import pandas as pd

from analysis.strategy_factory.shadow_paper_lifecycle_replay_2026 import overlay_contract


def test_overlay_contract_accepts_one_executable_policy():
    rows = pd.DataFrame({"overlay": ["static_BTC5_SOL4_ETH5", "static_BTC5_SOL4_ETH5"]})
    result = overlay_contract(rows)
    assert result["coherent"] is True
    assert result["overlay"] == "static_BTC5_SOL4_ETH5"


def test_overlay_contract_blocks_mixed_preapplied_risk_policies():
    rows = pd.DataFrame(
        {
            "overlay": [
                "static_BTC5_SOL4_ETH5",
                "cooldown_BTC5_SOL4_ETH5_loss5_n5_scale25",
            ]
        }
    )
    result = overlay_contract(rows)
    assert result["coherent"] is False
    assert result["overlay"] is None
    assert "no single executable risk policy" in result["reason"]
