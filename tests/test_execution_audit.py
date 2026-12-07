"""Unit and CLI tests for tools/execution_audit.py (Upgrade 1: Live Execution & Orderbook Fill Auditor)."""
from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

import pytest

TOOLS_DIR = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS_DIR))
import execution_audit as ea  # noqa: E402


def test_execution_audit_uses_stdlib_only():
    src = (TOOLS_DIR / "execution_audit.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert imported <= sys.stdlib_module_names


def test_book_impact_bps_exact_vwap_and_partial_depth():
    # Unsorted asks to verify ascending walk:
    # Level 1: 100.0 * 0.5 = $50
    # Level 2: 102.0 * 1.0 = $102 (cumulative $152)
    # Level 3: 105.0 * 2.0 = $210 (cumulative $362 total depth)
    asks = [["105.0", "2.0"], ["100.0", "0.5"], ["102.0", "1.0"]]

    # Exact $101 BUY order: $50 @ 100.0 (0.5 qty) + $51 @ 102.0 (0.5 qty) -> 1.0 qty -> VWAP = 101.0
    res_101 = ea.book_impact_bps(asks, "BUY", 101.0, ref_px=100.0)
    assert res_101["fits_top20"] is True
    assert res_101["fillable_usd"] == pytest.approx(362.0)
    assert res_101["filled_usd"] == pytest.approx(101.0)
    assert res_101["vwap"] == pytest.approx(101.0)
    assert res_101["slippage_bps"] == pytest.approx(100.0)
    assert res_101["levels_used"] == 2

    # Partial depth: $500 BUY exceeds $362 available top-20 depth
    res_500 = ea.book_impact_bps(asks, "BUY", 500.0, ref_px=100.0)
    expected_vwap = 362.0 / 3.5
    expected_slip = (expected_vwap - 100.0) / 100.0 * 1e4
    assert res_500["fits_top20"] is False
    assert res_500["fillable_usd"] == pytest.approx(362.0)
    assert res_500["filled_usd"] == pytest.approx(362.0)
    assert res_500["vwap"] == pytest.approx(expected_vwap)
    assert res_500["slippage_bps"] == pytest.approx(expected_slip)
    assert res_500["levels_used"] == 3

    # SELL into bids (descending walk): $100 @ 100.0 (1.0 qty) + $99 @ 99.0 (1.0 qty) -> VWAP = 199 / 2 = 99.5
    bids = [["99.0", "1.0"], ["100.0", "1.0"]]
    res_sell = ea.book_impact_bps(bids, "SELL", 199.0, ref_px=100.0)
    assert res_sell["fits_top20"] is True
    assert res_sell["vwap"] == pytest.approx(99.5)
    assert res_sell["slippage_bps"] == pytest.approx(50.0)

    # Price improvement on SELL when bid is above ref_px -> negative slippage bps
    res_imp = ea.book_impact_bps([["100.2", "5.0"]], "SELL", 50.0, ref_px=100.0)
    assert res_imp["slippage_bps"] == pytest.approx(-20.0)

    # Empty book
    res_empty = ea.book_impact_bps([], "BUY", 25.0, ref_px=100.0)
    assert res_empty["fits_top20"] is False
    assert res_empty["fillable_usd"] == 0.0
    assert res_empty["vwap"] is None
    assert res_empty["slippage_bps"] is None


def test_tp_queue_liquidity_usd():
    # LONG resting SELL limit TP at 115.0 fills against bids >= 115.0
    bids = [["115.9", "10"], ["115.0", "20"], ["114.9", "100"]]
    expected_long_liq = 115.9 * 10 + 115.0 * 20
    assert ea.tp_queue_liquidity_usd(bids, "SELL", 115.0) == pytest.approx(expected_long_liq)
    assert ea.tp_queue_liquidity_usd(bids, "LONG", 115.0) == pytest.approx(expected_long_liq)
    assert ea.tp_queue_liquidity_usd(bids, 1.0, 115.0) == pytest.approx(expected_long_liq)

    # SHORT resting BUY limit TP at 85.0 fills against asks <= 85.0
    asks = [["84.5", "10"], ["85.0", "5"], ["85.1", "200"]]
    expected_short_liq = 84.5 * 10 + 85.0 * 5
    assert ea.tp_queue_liquidity_usd(asks, "BUY", 85.0) == pytest.approx(expected_short_liq)
    assert ea.tp_queue_liquidity_usd(asks, "SHORT", 85.0) == pytest.approx(expected_short_liq)
    assert ea.tp_queue_liquidity_usd(asks, -1.0, 85.0) == pytest.approx(expected_short_liq)

    assert ea.tp_queue_liquidity_usd([], "SELL", 115.0) == 0.0
    assert ea.tp_queue_liquidity_usd(bids, "SELL", 0.0) == 0.0


def test_audit_xsm_watch_dedup_and_stats(tmp_path):
    xsm_dir = tmp_path / "xsm_paper"
    xsm_dir.mkdir()

    # Stops: 6 raw rows across sub-books, collapsing to 3 unique (day0, sym) events:
    # 1) (20000, AAAUSDT) LONG: level=100, price=99.5, slip=50.0 bps (3 sub-books -> counted once!)
    #    bids depth: 99.5 * 2 = $199 (fits $25 and $100, DOES NOT fit $500!)
    # 2) (20000, BBBUSDT) SHORT: level=50, price=50.5, slip=100.0 bps (2 sub-books -> counted once!)
    #    asks depth: 50.5 * 20 = $1010 (fits $25, $100, $500)
    # 3) (20007, AAAUSDT) LONG (different week!): level=100, price=98.0, slip=200.0 bps
    #    bids depth: 98.0 * 10 = $980 (fits $25, $100, $500)
    stop_rows = [
        dict(sub="K4_W6", day0=20000, sym="AAAUSDT", side=1.0, level=100.0, price=99.5, slip_bps=50.0, at_ms=1000,
             bids=[["99.5", "2.0"]], asks=[["99.6", "2.0"]]),
        dict(sub="K5_W6", day0=20000, sym="AAAUSDT", side=1.0, level=100.0, price=99.4, slip_bps=60.0, at_ms=1000,
             bids=[["99.4", "2.0"]], asks=[["99.6", "2.0"]]),
        dict(sub="K6_W6", day0=20000, sym="AAAUSDT", side=1.0, level=100.0, price=99.5, slip_bps=50.0, at_ms=1000,
             bids=[["99.5", "2.0"]], asks=[["99.6", "2.0"]]),
        dict(sub="K4_W6", day0=20000, sym="BBBUSDT", side=-1.0, level=50.0, price=50.5, slip_bps=100.0, at_ms=2000,
             bids=[["50.4", "20.0"]], asks=[["50.5", "20.0"]]),
        dict(sub="K7_W6", day0=20000, sym="BBBUSDT", side=-1.0, level=50.0, price=50.5, slip_bps=100.0, at_ms=2000,
             bids=[["50.4", "20.0"]], asks=[["50.5", "20.0"]]),
        dict(sub="K4_W6", day0=20007, sym="AAAUSDT", side=1.0, level=100.0, price=98.0, slip_bps=200.0, at_ms=3000,
             bids=[["98.0", "10.0"]], asks=[["98.1", "10.0"]]),
    ]
    (xsm_dir / "stops.jsonl").write_text("".join(json.dumps(r) + "\n" for r in stop_rows), encoding="utf-8")

    # TP touches: 6 raw rows collapsing to 4 unique (day0, sym):
    # - through_bps = [-5.0, 10.0, 30.0, 60.0]
    #   >= 0 bps: 3/4 = 0.75; >= 25 bps: 2/4 = 0.50; >= 50 bps: 1/4 = 0.25
    #   mean = 23.75, median = 20.0, p90 = 51.0
    tp_rows = [
        dict(sub="K4_W6", day0=20000, sym="T1USDT", side=1.0, tp_px=100.0, price=99.95, through_bps=-5.0, at_ms=100,
             bids=[["99.9", "10.0"]], asks=[["100.0", "10.0"]]),  # 0 resting bid liquidity >= 100.0
        dict(sub="K5_W6", day0=20000, sym="T1USDT", side=1.0, tp_px=100.0, price=99.95, through_bps=-5.0, at_ms=100,
             bids=[["99.9", "10.0"]], asks=[["100.0", "10.0"]]),
        dict(sub="K4_W6", day0=20000, sym="T2USDT", side=1.0, tp_px=100.0, price=100.10, through_bps=10.0, at_ms=200,
             bids=[["100.05", "4.0"], ["99.9", "10.0"]], asks=[["100.2", "5.0"]]),  # 400.2 USD
        dict(sub="K4_W6", day0=20000, sym="T3USDT", side=-1.0, tp_px=50.0, price=49.85, through_bps=30.0, at_ms=300,
             bids=[["49.8", "10.0"]], asks=[["49.9", "10.0"], ["50.0", "10.0"], ["50.2", "50.0"]]),  # 499 + 500 = 999.0 USD
        dict(sub="K8_W6", day0=20000, sym="T3USDT", side=-1.0, tp_px=50.0, price=49.85, through_bps=30.0, at_ms=300,
             bids=[["49.8", "10.0"]], asks=[["49.9", "10.0"], ["50.0", "10.0"], ["50.2", "50.0"]]),
        dict(sub="K4_W6", day0=20001, sym="T4USDT", side=1.0, tp_px=200.0, price=201.20, through_bps=60.0, at_ms=400,
             bids=[["201.0", "10.0"]], asks=[["201.2", "5.0"]]),  # 2010.0 USD
    ]
    (xsm_dir / "tp_touches.jsonl").write_text("".join(json.dumps(r) + "\n" for r in tp_rows), encoding="utf-8")

    # Pass parent tmp_path to verify automatic xsm_paper subdir discovery as well
    res = ea.audit_xsm_watch(tmp_path)
    st = res["stops"]
    assert st["raw_count"] == 6 and st["count"] == 3
    assert st["slip_bps"]["mean"] == pytest.approx((50.0 + 100.0 + 200.0) / 3, abs=1e-3)
    assert st["slip_bps"]["median"] == pytest.approx(100.0)
    assert st["slip_bps"]["p90"] == pytest.approx(180.0)
    assert st["slip_bps"]["max"] == pytest.approx(200.0)
    assert st["book_impact"]["25"]["fits_top20_rate"] == pytest.approx(1.0)
    assert st["book_impact"]["100"]["fits_top20_rate"] == pytest.approx(1.0)
    assert st["book_impact"]["500"]["fits_top20_count"] == 2
    assert st["book_impact"]["500"]["fits_top20_rate"] == pytest.approx(2 / 3, abs=1e-4)

    tp = res["tp_touches"]
    assert tp["raw_count"] == 6 and tp["count"] == 4
    assert tp["through_bps"]["mean"] == pytest.approx(23.75)
    assert tp["through_bps"]["median"] == pytest.approx(20.0)
    assert tp["through_bps"]["p90"] == pytest.approx(51.0)
    assert tp["pass_rates"]["gte_0_bps"] == pytest.approx(0.75)
    assert tp["pass_rates"]["gte_25_bps"] == pytest.approx(0.50)
    assert tp["pass_rates"]["gte_50_bps"] == pytest.approx(0.25)
    assert tp["queue_liquidity_usd"]["n_with_book"] == 4
    assert tp["queue_liquidity_usd"]["nonzero_count"] == 3
    assert tp["queue_liquidity_usd"]["nonzero_rate"] == pytest.approx(0.75)
    assert tp["queue_liquidity_usd"]["mean"] == pytest.approx((0.0 + 400.2 + 999.0 + 2010.0) / 4, abs=1e-2)


def test_audit_live_vs_mirror_and_empty_state(tmp_path):
    # 1) Empty / brand-new directories -> clean zero-count report, zero exceptions
    empty_live = tmp_path / "empty_live"
    empty_fleet = tmp_path / "empty_fleet"
    empty_live.mkdir()
    empty_fleet.mkdir()
    (empty_live / "status.json").write_text(json.dumps(dict(equity=25.0, peak=25.0, killed=False, coins={}, events=[])), encoding="utf-8")
    (empty_live / "events.jsonl").write_text("", encoding="utf-8")

    empty_res = ea.audit_live_vs_mirror(empty_live, empty_fleet)
    assert empty_res["live"]["present"] is True
    assert empty_res["live"]["equity"] == 25.0
    assert empty_res["live"]["fills"]["total"] == 0
    assert empty_res["live"]["fills"]["market_fallback_ratio"] is None
    assert empty_res["live"]["tp"]["placed"] == 0
    assert empty_res["live"]["tp"]["filled"] == 0
    assert empty_res["live"]["tp"]["rejected"] == 0
    assert empty_res["live"]["anomalies"]["total_errors"] == 0
    assert empty_res["mirror"]["present"] is False
    assert empty_res["comparison"]["live_vs_mirror"]["equity_diff_usd"] is None

    # Empty xsm_watch as well
    empty_xsm = ea.audit_xsm_watch(tmp_path / "missing_xsm")
    assert empty_xsm["stops"]["count"] == 0
    assert empty_xsm["tp_touches"]["count"] == 0
    assert empty_xsm["tp_touches"]["pass_rates"]["gte_50_bps"] is None

    # 2) Full synthetic live vs H_SOL_SPK_25 mirror & H_SOL_25 raw mirror
    live_dir = tmp_path / "live"
    fleet_dir = tmp_path / "fleet"
    mirror_dir = fleet_dir / "H_SOL_SPK_25"
    raw_dir = fleet_dir / "H_SOL_25"
    for d in (live_dir, mirror_dir, raw_dir):
        d.mkdir(parents=True)

    (live_dir / "equity.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in (
            dict(at="2026-12-06T00:03:00Z", equity=25.00),
            dict(at="2026-12-07T12:00:00Z", equity=26.25),
        )),
        encoding="utf-8",
    )
    (live_dir / "status.json").write_text(
        json.dumps(dict(
            mode="live", leg="H", equity=26.25, peak=26.50, killed=False,
            day="2026-12-07T00:00:00Z",
            coins=dict(SOL=dict(P=100.0, target=-0.35)),
        )),
        encoding="utf-8",
    )
    # Day 1: LIMIT entry filled (cl1206SOL1, SELL @ 70.07 vs P=70.0 -> -10 bps improvement), TP placed & filled
    # Day 2: LIMIT missed -> MARKET fallback filled (cm1207SOL1, SELL @ 99.80 vs P=100.0 -> +20 bps adverse),
    #        TP rejected once, then MISMATCH + TP_CANCEL_ERROR + STOPPED
    live_events = [
        dict(kind="PLAN", day="2026-12-06T00:00:00Z", equity=25.00, coins=dict(SOL=dict(target=-0.50, w=-1.5, P=70.0))),
        dict(kind="LIMIT", symbol="SOL", side="SELL", qty=0.50, price=70.07, reduce_only=False, cid="cl1206SOL1", at="2026-12-06T00:03:00Z"),
        dict(kind="FILL_OBSERVED", symbol="SOL", cid="cl1206SOL1", status="FILLED", executed_qty="0.50", at="2026-12-06T00:05:00Z"),
        dict(kind="STOP", symbol="SOL", trigger=76.0, cid="cs1206SOL1", at="2026-12-06T00:05:00Z"),
        dict(kind="TP_PLACED", symbol="SOL", side="BUY", qty=0.50, price=65.80, cid="ct1206SOL1", at="2026-12-06T00:05:00Z"),
        dict(kind="TP_FILLED", symbol="SOL", px=65.80, pnl=2.135, fee=0.006, order="ct1206SOL1", at="2026-12-06T14:00:00Z"),
        dict(kind="PLAN", day="2026-12-07T00:00:00Z", equity=26.25, coins=dict(SOL=dict(target=-0.35, w=-1.5))),
        dict(kind="LIMIT", symbol="SOL", side="SELL", qty=0.35, price=100.05, reduce_only=False, cid="cl1207SOL1", at="2026-12-07T00:03:00Z"),
        dict(kind="MARKET", symbol="SOL", qty=-0.35, reduce_only=False, cid="cm1207SOL1", at="2026-12-07T01:02:00Z"),
        dict(kind="FILL_OBSERVED", symbol="SOL", cid="cm1207SOL1", status="FILLED", executed_qty="0.35", price=99.80, at="2026-12-07T01:02:00Z"),
        dict(kind="STOP", symbol="SOL", trigger=108.0, cid="cs1207SOL1", at="2026-12-07T01:02:00Z"),
        dict(kind="TP_REJECTED", symbol="SOL", price=94.0, error="post-only", at="2026-12-07T01:02:00Z"),
        dict(kind="TP_PLACED", symbol="SOL", side="BUY", qty=0.35, price=94.0, cid="ct1207SOL1", at="2026-12-07T01:15:00Z"),
        dict(kind="TP_CANCEL_ERROR", symbol="SOL", cid="ct1207SOL1", error="timeout", at="2026-12-07T05:00:00Z"),
        dict(kind="STOPPED", symbol="SOL", px=108.0, pnl=-2.87, fee=0.015, order="cs1207SOL1", at="2026-12-07T05:00:00Z"),
        dict(kind="MISMATCH", symbol="SOL", position=-0.10, expected=0.0, at="2026-12-07T06:00:00Z"),
        # Also include a reduce-only exit FILL that must NOT be counted as entry slippage
        dict(kind="FILL", symbol="SOL", side="BUY", qty=0.10, price=109.0, reduce_only=True, order_type="MARKET", at="2026-12-07T06:05:00Z"),
    ]
    (live_dir / "events.jsonl").write_text("".join(json.dumps(r) + "\n" for r in live_events), encoding="utf-8")

    # Add exchange_journal on live_dir to verify commission & funding aggregation
    jdir = live_dir / "exchange_journal"
    jdir.mkdir()
    (jdir / "2026-12-07.json").write_text(
        json.dumps(dict(
            symbol="SOLUSDT",
            orders=[dict(orderId=101, clientOrderId="cm1207SOL1", side="SELL", type="MARKET", avgPrice="99.80", executedQty="0.35", reduceOnly=False)],
            fills=[dict(id=1, orderId=101, side="SELL", price="99.80", qty="0.35", commission="0.0157", commissionAsset="USDT", realizedPnl="0.0")],
            stops=[],
            income=[dict(incomeType="FUNDING_FEE", tranId=99, asset="USDT", income="0.012")],
        )),
        encoding="utf-8",
    )

    # Mirror H_SOL_SPK_25: 25.00 -> 26.00, both entries filled as LIMIT with 0 bps slip
    (mirror_dir / "equity.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in (
            dict(at="2026-12-06T00:03:00Z", equity=25.00),
            dict(at="2026-12-07T12:00:00Z", equity=26.00),
        )),
        encoding="utf-8",
    )
    (mirror_dir / "status.json").write_text(
        json.dumps(dict(mode="dry", leg="H", equity=26.00, peak=26.20, killed=False, day="2026-12-07T00:00:00Z")),
        encoding="utf-8",
    )
    (mirror_dir / "events.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in (
            dict(kind="PLAN", day="2026-12-06T00:00:00Z", equity=25.00, coins=dict(SOL=dict(target=-0.50, w=-1.5, P=70.0))),
            dict(kind="LIMIT", symbol="SOL", side="SELL", qty=0.50, price=70.0, reduce_only=False, cid="cl1206SOL1", at="2026-12-06T00:03:00Z"),
            dict(kind="FILL_OBSERVED", symbol="SOL", cid="cl1206SOL1", status="FILLED", executed_qty="0.50", at="2026-12-06T00:05:00Z"),
            dict(kind="TP_PLACED", symbol="SOL", side="BUY", qty=0.50, price=65.80, cid="ct1206SOL1", at="2026-12-06T00:05:00Z"),
            dict(kind="TP_FILLED", symbol="SOL", px=65.80, pnl=2.10, fee=0.005, order="ct1206SOL1", at="2026-12-06T14:00:00Z"),
        )),
        encoding="utf-8",
    )

    # Raw baseline H_SOL_25 via fleet.json fallback
    (fleet_dir / "fleet.json").write_text(
        json.dumps(dict(accounts=dict(
            H_SOL_SPK_25=dict(equity=26.00, total_pct=4.0, peak=26.20, killed=False),
            H_SOL_25=dict(equity=24.50, total_pct=-2.0, peak=25.00, killed=False),
        ))),
        encoding="utf-8",
    )

    res = ea.audit_live_vs_mirror(live_dir, fleet_dir)
    lv = res["live"]
    # Fills: cl1206SOL1 (LIMIT), cm1207SOL1 (MARKET), plus extra reduce_only MARKET FILL => 3 total (1 limit, 2 market)
    assert lv["fills"]["total"] == 3
    assert lv["fills"]["limit"] == 1
    assert lv["fills"]["market"] == 2
    assert lv["fills"]["market_fallback_ratio"] == pytest.approx(2 / 3, abs=1e-4)

    # TP lifecycle
    assert lv["tp"]["placed"] == 2
    assert lv["tp"]["filled"] == 1
    assert lv["tp"]["rejected"] == 1
    assert lv["tp"]["cancel_errors"] == 1
    assert lv["tp"]["fill_rate"] == pytest.approx(0.5)

    # Stops & anomalies
    assert lv["stops"]["placed"] == 2
    assert lv["stops"]["triggered"] == 1
    assert lv["anomalies"]["mismatch"] == 1
    assert lv["anomalies"]["total_errors"] == 2  # TP_REJECTED + TP_CANCEL_ERROR

    # Entry slippage: cl1206SOL1 (-10.0 bps) and cm1207SOL1 (+20.0 bps); reduce_only exit excluded -> mean = +5.0 bps
    assert lv["entry_slippage_bps"]["count"] == 2
    assert lv["entry_slippage_bps"]["mean"] == pytest.approx(5.0)
    assert lv["entry_slippage_bps"]["by_type"]["LIMIT"]["mean"] == pytest.approx(-10.0)
    assert lv["entry_slippage_bps"]["by_type"]["MARKET"]["mean"] == pytest.approx(20.0)

    # Costs from exchange_journal
    assert lv["costs"]["source"] == "exchange_journal"
    assert lv["costs"]["commission_paid_usd"] == pytest.approx(0.0157)
    assert lv["costs"]["funding_net_usd"] == pytest.approx(0.012)

    # Live vs mirror comparison
    cmp_lm = res["comparison"]["live_vs_mirror"]
    assert cmp_lm["equity_diff_usd"] == pytest.approx(0.25)
    assert cmp_lm["equity_diff_pct"] == pytest.approx((26.25 / 26.00 - 1.0) * 100.0, abs=1e-3)
    assert cmp_lm["return_diff_pct"] == pytest.approx(5.0 - 4.0, abs=1e-3)
    assert cmp_lm["entry_slippage_diff_bps"] == pytest.approx(5.0 - 0.0, abs=1e-3)

    cmp_lr = res["comparison"]["live_vs_raw_mirror"]
    assert cmp_lr["equity_diff_usd"] == pytest.approx(1.75)


def test_dry_account_fees_and_cross_day_p_isolation(tmp_path):
    acct = tmp_path / "acct"
    acct.mkdir()
    # state.json uses integer ms day (2026-12-07T00:00:00Z = 1796601600000 ms), with P=100.0
    (acct / "state.json").write_text(
        json.dumps(dict(day=1796601600000, peak=25.0, killed=False, coins=dict(SOL=dict(P=100.0)))),
        encoding="utf-8",
    )
    # Day 1 (2026-12-06) MARKET fill had NO PLAN P; Day 2 state.json P=100 MUST NOT leak onto Day 1!
    # Day 2 (2026-12-07) MARKET fill matches state.json day (2026-12-07) -> uses P=100.0!
    (acct / "events.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in (
            dict(kind="MARKET", symbol="SOL", qty=0.5, reduce_only=False, cid="cm1206SOL1", at="2026-12-06T01:02:00Z"),
            dict(kind="FILL_OBSERVED", symbol="SOL", cid="cm1206SOL1", status="FILLED", executed_qty="0.5", at="2026-12-06T01:02:00Z"),
            dict(kind="MARKET", symbol="SOL", qty=0.5, reduce_only=False, cid="cm1207SOL1", at="2026-12-07T01:02:00Z"),
            dict(kind="FILL_OBSERVED", symbol="SOL", cid="cm1207SOL1", status="FILLED", executed_qty="0.5", at="2026-12-07T01:02:00Z"),
            dict(kind="TP_FILLED", symbol="SOL", px=106.0, pnl=3.0, fee=0.01, order="ct1207SOL1", at="2026-12-07T12:00:00Z"),
        )),
        encoding="utf-8",
    )
    # dry_account.json supplies fill prices and fees, with ct1207SOL1 overlapping TP_FILLED fee -> no double-counting
    (acct / "dry_account.json").write_text(
        json.dumps(dict(fills=[
            dict(at="2026-12-06T01:02:00Z", symbol="SOL", side="BUY", qty=0.5, price=70.0, fee=0.015, kind="MARKET", cid="cm1206SOL1"),
            dict(at="2026-12-07T01:02:00Z", symbol="SOL", side="BUY", qty=0.5, price=100.3, fee=0.022, kind="MARKET", cid="cm1207SOL1"),
            dict(at="2026-12-07T12:00:00Z", symbol="SOL", side="SELL", qty=0.5, price=106.0, fee=0.01, kind="LIMIT", cid="ct1207SOL1"),
        ])),
        encoding="utf-8",
    )
    res = ea.audit_live_vs_mirror(acct, tmp_path / "no_fleet")
    lv = res["live"]
    assert lv["day"] == "2026-12-07"
    assert lv["fills"]["total"] == 2 and lv["fills"]["market"] == 2
    # Only Day 2 fill (100.3 vs P=100.0 -> +30.0 bps) is scored; Day 1 fill (70.0) was NOT poisoned by Day 2 P=100.0
    assert lv["entry_slippage_bps"]["count"] == 1
    assert lv["entry_slippage_bps"]["mean"] == pytest.approx(30.0)
    # Commission = 0.015 + 0.022 + 0.01 = 0.047 (ct1207SOL1 counted once)
    assert lv["costs"]["source"] == "dry_account"
    assert lv["costs"]["commission_paid_usd"] == pytest.approx(0.047)


def test_cli_writes_json_and_markdown_and_prints_summary(tmp_path):
    live_dir = tmp_path / "live"
    fleet_dir = tmp_path / "fleet"
    xsm_dir = tmp_path / "xsm"
    live_dir.mkdir()
    (fleet_dir / "H_SOL_SPK_25").mkdir(parents=True)
    xsm_dir.mkdir()

    (live_dir / "status.json").write_text(json.dumps(dict(mode="live", leg="H", equity=25.0, peak=25.0, killed=False)), encoding="utf-8")
    (fleet_dir / "H_SOL_SPK_25" / "status.json").write_text(json.dumps(dict(mode="dry", leg="H", equity=25.0, peak=25.0, killed=False)), encoding="utf-8")
    (xsm_dir / "tp_touches.jsonl").write_text(
        json.dumps(dict(sub="K4_W6", day0=20000, sym="SOLUSDT", side=1.0, tp_px=100.0, price=100.6,
                        through_bps=60.0, at_ms=100, bids=[["100.5", "10.0"]], asks=[["100.7", "10.0"]])) + "\n",
        encoding="utf-8",
    )

    out_json = tmp_path / "out" / "audit.json"
    out_md = tmp_path / "out" / "audit.md"
    proc = subprocess.run(
        [
            sys.executable,
            str(TOOLS_DIR / "execution_audit.py"),
            "--live-dir", str(live_dir),
            "--fleet-dir", str(fleet_dir),
            "--xsm-dir", str(xsm_dir),
            "--out-json", str(out_json),
            "--out-md", str(out_md),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    stdout_data = json.loads(proc.stdout)
    file_data = json.loads(out_json.read_text(encoding="utf-8"))
    assert stdout_data["schema_version"] == "execution_audit_v1"
    assert file_data["xsm_watch"]["tp_touches"]["pass_rates"]["gte_50_bps"] == 1.0
    md = out_md.read_text(encoding="utf-8")
    assert "H_SOL_SPK_25" in md
    assert "TP Touches" in md
    assert "100.0%" in md
