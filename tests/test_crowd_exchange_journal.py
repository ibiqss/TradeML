"""Read-only exchange evidence, inclusive pagination, recovery and attribution."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import crowd_exchange_journal as journal
import live_vs_paper


D = 1794873600000
SYM = journal.SYMBOL


class Exchange:
    def __init__(self):
        self.data = {
            "userTrades": [dict(id=9, orderId=7, time=D + 6, symbol=SYM, commission="0.002", commissionAsset="USDT",
                                price="71.52", qty="0.14", side="SELL", realizedPnl="0", maker=True)],
            "income": [dict(tranId=1, time=D + 7, symbol=SYM, incomeType="FUNDING_FEE", asset="USDT", income="-0.004")],
            "allOrders": [dict(orderId=7, time=D + 5, symbol=SYM, type="LIMIT", status="NEW", clientOrderId="cl1")],
            "allAlgoOrders": [], "positionRisk": [dict(symbol=SYM, positionAmt="-0.14")],
            "openOrders": [], "openAlgoOrders": [],
        }

    def _call(self, method, path, params, signed):
        assert method == "GET" and signed and params["symbol"] == SYM
        name = path.rsplit("/", 1)[-1]
        records = self.data[name]
        if records is None:
            raise TimeoutError("offline")
        if "startTime" in params:
            return [r for r in records if params["startTime"] <= r.get("time", r.get("updateTime")) <= params["endTime"]][:params["limit"]]
        return records


def test_backfill_retries_and_late_records_without_double_count(tmp_path):
    ex = Exchange()
    root = tmp_path / "exchange_journal"
    def run(now):
        journal.collect(ex, root, D, now, lambda: now + 2)
    run(D + 10)
    ex.data["income"] = None
    with pytest.raises(TimeoutError):
        run(D + 20)
    assert json.loads((root / "status.json").read_text())["through_ms"] == D + 10
    ex.data["income"] = Exchange().data["income"]
    ex.data["allOrders"][0]["status"] = "FILLED"
    ex.data["income"].append(dict(tranId=1, time=D + 6, symbol=SYM, incomeType="COMMISSION", asset="USDT", income="-0.002"))
    run(D + journal.DAY + 10)
    run(D + journal.DAY + 10)
    book = json.loads((root / (journal.day_name(D) + ".json")).read_text())
    assert len(book["fills"]) == 1 and len(book["income"]) == 2
    assert book["orders"][0]["status"] == "FILLED" and len(book["observations"]) == 1
    assert json.loads((root / "status.json").read_text())["pending_days"] == []
    today = json.loads((root / (journal.day_name(D + journal.DAY) + ".json")).read_text())
    assert today["fills"] == [] and len(today["observations"]) == 1


def test_full_page_is_split_and_unrepresentable_page_fails():
    ex = Exchange()
    ex.data["userTrades"] = [dict(id=i, symbol=SYM, time=D + i // 600) for i in range(1100)]
    result = journal.history(ex, "fills", D, D + 1)
    assert len({r["id"] for r in result}) == 1100
    for r in ex.data["userTrades"]:
        r["time"] = D
    with pytest.raises(ValueError, match="page limit"):
        journal.history(ex, "fills", D, D + 1)


def test_stop_created_yesterday_is_returned_on_cancel_day(tmp_path):
    ex = Exchange()
    later = D + journal.DAY
    ex.data["allAlgoOrders"] = [dict(symbol=SYM, algoId=23, createTime=D+8, updateTime=later+1,
                                     algoStatus="CANCELED", triggerTime=0)]
    journal.collect(ex, tmp_path, D, later+10, lambda: later+11)
    older = json.loads((tmp_path / (journal.day_name(D) + ".json")).read_text())
    newer = json.loads((tmp_path / (journal.day_name(later) + ".json")).read_text())
    assert not older["stops"]
    assert newer["stops"][0]["createTime"] == D+8 and newer["stops"][0]["triggerTime"] == 0


def test_daily_report_separates_actual_fills_from_intent_and_accounts_for_fee_asset(tmp_path):
    ex = Exchange()
    ex.data["allOrders"].append(dict(orderId=8, time=D + 8, symbol=SYM, type="MARKET", status="FILLED", clientOrderId="ios_123"))
    ex.data["userTrades"].append(dict(ex.data["userTrades"][0], id=10, orderId=8, side="BUY", commissionAsset="BNB", commission="0.00003"))
    (tmp_path / "events.jsonl").write_text(json.dumps(dict(at=journal.day_name(D)+"T00:00:01Z", kind="LIMIT", cid="cl1", symbol="SOL"))+"\n")
    journal.collect(ex, tmp_path / "exchange_journal", D, D + 20, lambda: D + 21)
    day = live_vs_paper.report(tmp_path, tmp_path / "paper", "G")["days"][0]
    assert day["fees"] is None and day["fees_by_asset"] == {"USDT": "0.002", "BNB": "0.00003"}
    assert day["funding_by_asset"] == {"USDT": "-0.004"}
    assert [f["origin"] for f in day["executions"]] == ["bot", "app"]
    assert day["order_events"] == ["SOL:LIMIT"] and day["fills"] == ["SOLUSDT:LIMIT", "SOLUSDT:MARKET"]
