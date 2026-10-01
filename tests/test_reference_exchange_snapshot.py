import json
from datetime import datetime, timezone
from deploy.reference_exchange_snapshot import snapshot, SYMBOLS


class FakeExchange:
    def load_time_difference(self):
        self.synchronized = True
        return 1234
    def fapiPublicGetExchangeInfo(self):
        return dict(symbols=[dict(symbol=s+"USDT",contractType="PERPETUAL",status="TRADING",filters=[
            dict(filterType="PRICE_FILTER",tickSize="0.1"),
            dict(filterType="MARKET_LOT_SIZE",stepSize="0.001",minQty="0.001",maxQty="1000"),
            dict(filterType="MIN_NOTIONAL",notional="100")]) for s in SYMBOLS])
    def fapiPrivateGetCommissionRate(self,request):
        assert self.synchronized
        return dict(makerCommissionRate="0.0002",takerCommissionRate="0.0005",secret="not-for-output")
    def fapiPrivateGetLeverageBracket(self,request):
        assert self.synchronized
        return [dict(symbol=request["symbol"],brackets=[dict(notionalFloor=0,notionalCap=1000000,
                    maintMarginRatio=.005,cum=0,initialLeverage=20)])]


def test_snapshot_allowlist_units_and_fixed_clock_hash():
    clock=datetime(2026,9,8,tzinfo=timezone.utc)
    a=snapshot(FakeExchange(),now=clock)
    assert a==snapshot(FakeExchange(),now=clock)
    assert a["status"]=="VERIFIED"
    assert a["fees"]["BTC"]["taker_bps"]==5.
    assert a["rules"]["BTC"]["min_notional"]==100.
    assert "not-for-output" not in json.dumps(a)


def test_missing_account_fails_brackets_but_not_fee_conservatism():
    class Missing(FakeExchange):
        def fapiPrivateGetCommissionRate(self,request):
            raise RuntimeError("secret signed URL should not escape")
        def fapiPrivateGetLeverageBracket(self,request):
            raise RuntimeError("secret signed URL should not escape")
    result=snapshot(Missing())
    assert result["status"]=="NON_COMPARABLE"
    assert result["fees"]["ETH"]["source"]=="FALLBACK_CONSERVATIVE"
    assert "signed URL" not in json.dumps(result)
