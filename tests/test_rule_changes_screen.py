import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import rule_changes_screen as rcs  # noqa: E402

LEV_HDR = [["Previous Leverage and Margin Tiers", "New Leverage and Margin Tiers"],
           ["Leverage Before Change", "Position Before", "MMR Before", "Leverage After Change", "Position After", "MMR After"]]


def test_collateral_table():
    t = [["Assets", "Collateral Ratio (Before)", "Collateral Ratio (After)"], ["VET", "80%", "75%"], ["ARB", "70%", "75%"], ["EOS", "80%", "80%"]]
    assert rcs.coll_changes([t]) == [("VET", "COLL_CUT"), ("ARB", "COLL_RAISE")]


def test_leverage_tables_pair_with_symbols_in_order():
    text = "update ... at 2024-09-10 07:30 (UTC) FETUSDT (USDⓈ-M Perpetual Contract) | 1000FLOKIUSDT (USDⓈ-M Perpetual Contract)"
    t1 = LEV_HDR + [["16 - 20x", "0 < P", "1.5%", "51 - 75x", "0 < P", "1%"]]
    t2 = LEV_HDR + [["21 - 50x", "0 < P", "1.5%", "NA"], ["11 - 20x", "x", "2.5%", "11 - 20x", "x", "2.5%"]]
    assert rcs.lev_changes(text, [t1, t2]) == [("FET", "LEV_RAISE"), ("1000FLOKI", "LEV_CUT")]
    assert rcs.first_time(text) == pd.Timestamp("2024-09-10 07:30", tz="UTC")


def test_margin_pairs():
    text = "Binance Margin will delist the ASTR/BUSD, GALA/BTC and USDC/USDT cross margin pairs at 2023-08-17 06:00 (UTC)."
    assert rcs.mdel_changes(text) == [("ASTR", "MDEL"), ("GALA", "MDEL")]


def test_events_and_windows():
    doc = dict(title="x", fam="COLL", releaseDate=int(pd.Timestamp("2025-05-06 10:20", tz="UTC").value // 10**6),
               text="Binance will update the collateral ratio ... from 2025-05-09 06:00 (UTC). Existing positions opened before the update will be affected",
               tables=[[["Assets", "Collateral Ratio (Before)", "Collateral Ratio (After)"], ["VET", "80%", "75%"]]])
    e = rcs.events_from(doc)[0]
    assert e["fam"] == "COLL_CUT" and e["affected"] and e["t_eff"] == pd.Timestamp("2025-05-09 06:00", tz="UTC")
    w = rcs.windows(e)
    assert w["PRE"] == (pd.Timestamp("2025-05-06 12:00", tz="UTC"), 66) and w["POST"] == (pd.Timestamp("2025-05-09 07:00", tz="UTC"), 72)
