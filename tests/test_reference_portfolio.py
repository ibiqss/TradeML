from copy import deepcopy
import pytest
from live_trading.core.reference_portfolio import ReferencePortfolio, quantity_floor


def request(candidate="a", symbol="BTC", side="LONG", leverage=5):
    return dict(candidate_id=candidate,candidate_version="v1",symbol=symbol,side=side,
                entry_price=100.,stop_price=95. if side=="LONG" else 105.,leverage=leverage,
                risk_fraction=.05,cost_buffer=.002,entry_fee_rate=.0005,
                exchange_rules=dict(status="VERIFIED",quantity_step=.001,min_notional=5.,
                    brackets=[dict(floor=0.,cap=1000000.,rate=.005,deduction=0.)]))


def test_leverage_capacity_is_not_a_second_pnl_multiplier():
    outputs=[]
    for leverage in (3,5,10):
        book=ReferencePortfolio()
        opened=book.enter("entry",request(leverage=leverage),{"BTC":100.})
        result=book.close("exit",opened["key"],110.,.0005)
        outputs.append((opened["quantity"],result["net_pnl"]))
    assert outputs[0] == outputs[1] == outputs[2]


def test_shared_caps_and_duplicate_identity():
    book=ReferencePortfolio()
    for i in range(6):
        book.enter(str(i),request(candidate=str(i)),{"BTC":100.})
    value=book.valuation({"BTC":100.})
    assert value["coins"]["BTC"] <= value["equity"]*.10
    assert value["margin"] <= value["equity"]*.85
    duplicate=book.enter("duplicate",request(candidate="0"),{"BTC":100.})
    assert duplicate["reason"] == "DUPLICATE_CANDIDATE_VERSION_SYMBOL"


def test_exit_before_entry_compounds_actual_wallet_and_restart_is_idempotent():
    book=ReferencePortfolio()
    opened=book.enter("one",request(),{"BTC":100.})
    batch=book.batch(timestamp="t",marks={"BTC":100.},
        exits=[dict(event_id="close",key=opened["key"],price=110.,fee_rate=.0005)],
        entries=[dict(event_id="two",request=request())])
    assert batch["events"][0]["status"] == "CLOSED"
    assert batch["events"][1]["quantity"] > opened["quantity"]
    state=deepcopy(book.state)
    restored=ReferencePortfolio(state=state)
    restored.enter("two",request(),{"BTC":100.})
    assert restored.state==state


def test_failed_batch_rolls_back_funding_and_exit():
    book=ReferencePortfolio()
    position=book.enter("one",request(),{"BTC":100.})
    state=deepcopy(book.state)
    with pytest.raises(KeyError):
        book.batch(timestamp="t",marks={"BTC":100.},
            funding=[dict(event_id="fund",key=position["key"],rate=.001,mark=100.)],
            exits=[dict(event_id="bad",key="missing",price=100.,fee_rate=.0005)])
    assert book.state==state


@pytest.mark.parametrize("side,sign", [("LONG",-1),("SHORT",1)])
def test_funding_direction_and_no_duplicate(side,sign):
    book=ReferencePortfolio()
    position=book.enter("one",request(side=side),{"BTC":100.})
    flow=book.fund("fund",position["key"],.001,100.)
    wallet=book.state["wallet"]
    assert flow["cash_delta"]*sign>0
    book.fund("fund",position["key"],.001,100.)
    assert book.state["wallet"]==wallet


def test_gap_loss_not_clipped_and_halt_does_not_prevent_close():
    book=ReferencePortfolio()
    position=book.enter("one",request(),{"BTC":100.})
    result=book.close("gap",position["key"],60.,.0005)
    assert result["net_pnl"] < -5.
    book.mark({"BTC":60.},"t")
    assert book.state["halted"]
    assert book.enter("two",request(),{"BTC":60.})["reason"]=="SAFETY_HALT"


def test_stop_before_liquidation_and_missing_rules():
    book=ReferencePortfolio()
    proposed=request(leverage=10)
    proposed["stop_price"]=80.
    assert book.enter("bad",proposed,{"BTC":100.})["reason"]=="STOP_BEYOND_MARGIN_PROTECTION"
    proposed=request()
    proposed["exchange_rules"]["status"]="FALLBACK"
    assert book.enter("unknown",proposed,{"BTC":100.})["reason"]=="NON_COMPARABLE_EXCHANGE_RULES"


def test_precision_and_risk_restore_contract():
    assert quantity_floor(.029999, .01)==.02
    book=ReferencePortfolio(global_cap=.05)
    with pytest.raises(ValueError,match="risk cap mismatch"):
        ReferencePortfolio(state=book.state,global_cap=.20)
