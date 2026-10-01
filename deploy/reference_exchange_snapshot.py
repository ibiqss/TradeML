"""Read-only Binance execution evidence. Never submits orders or changes leverage.

Only allowlisted fee/filter/bracket fields are written; raw account responses,
credentials, signed URLs and exception strings never enter the output.
"""
import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import os

SYMBOLS = ("BTC", "ETH", "SOL")


def snapshot(exchange, *, now=None):
    now = now or datetime.now(timezone.utc)
    result = dict(schema_version="three_reference_exchange_snapshot_v1", queried_at=now.isoformat(),
                  expires_at=(now+timedelta(hours=24)).isoformat(), source="BINANCE_USDM_READ_ONLY",
                  fees={}, rules={}, failures=[], live_execution_enabled=False)
    # Synchronize the signing clock, not the host OS clock. Required before
    # private requests: a reachable public API does not validate timestamps.
    try:
        result["signing_time_difference_ms"] = int(exchange.load_time_difference())
    except Exception as exc:
        result["failures"].append(dict(scope="signing_clock", error_type=type(exc).__name__))
    try:
        response = exchange.fapiPublicGetExchangeInfo()
        items = {row["symbol"]:row for row in response["symbols"]}
        for symbol in SYMBOLS:
            row = items[symbol+"USDT"]
            filters = {item["filterType"]:item for item in row["filters"]}
            lot = filters["MARKET_LOT_SIZE"]
            result["rules"][symbol] = dict(status="NON_COMPARABLE", price_tick=float(filters["PRICE_FILTER"]["tickSize"]),
                quantity_step=float(lot["stepSize"]), min_quantity=float(lot["minQty"]),
                max_quantity=float(lot["maxQty"]), min_notional=float(filters["MIN_NOTIONAL"]["notional"]),
                contract_type=row["contractType"], trading_status=row["status"], brackets=[])
    except Exception as exc:
        result["failures"].append(dict(scope="exchange_info", error_type=type(exc).__name__))
    for symbol in SYMBOLS:
        try:
            fee = exchange.fapiPrivateGetCommissionRate({"symbol":symbol+"USDT"})
            maker, taker = float(fee["makerCommissionRate"])*10000,float(fee["takerCommissionRate"])*10000
            if not 0<=maker<=100 or not 0<=taker<=100:
                raise ValueError("invalid fee")
            result["fees"][symbol] = dict(maker_bps=maker,taker_bps=taker,source="ACCOUNT_API")
        except Exception as exc:
            result["fees"][symbol] = dict(maker_bps=2.,taker_bps=5.,source="FALLBACK_CONSERVATIVE")
            result["failures"].append(dict(scope=symbol+"_fee",error_type=type(exc).__name__))
        try:
            response = exchange.fapiPrivateGetLeverageBracket({"symbol":symbol+"USDT"})
            row = next(item for item in response if item["symbol"]==symbol+"USDT")
            brackets=[dict(floor=float(b["notionalFloor"]),cap=float(b["notionalCap"]),rate=float(b["maintMarginRatio"]),
                           deduction=float(b["cum"]),max_leverage=int(b["initialLeverage"])) for b in row["brackets"]]
            # LeverageBracket already returns account-adjusted notional ranges;
            # do not multiply notionalCoef again.
            from live_trading.core.reference_portfolio import ReferencePortfolio
            for b in brackets:
                ReferencePortfolio.maintenance((b["floor"]+b["cap"])/2,brackets)
            rule=result["rules"][symbol]
            rule["brackets"]=brackets
            if rule["contract_type"]=="PERPETUAL" and rule["trading_status"]=="TRADING":
                rule["status"]="VERIFIED"
        except Exception as exc:
            result["failures"].append(dict(scope=symbol+"_brackets",error_type=type(exc).__name__))
    result["status"] = "VERIFIED" if all(result["rules"].get(s,{}).get("status")=="VERIFIED" for s in SYMBOLS) else "NON_COMPARABLE"
    result["snapshot_sha256"] = hashlib.sha256(json.dumps(result,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():
        parser.error("immutable snapshot already exists")
    import ccxt
    from dotenv import dotenv_values
    root=Path(__file__).resolve().parents[1]
    env={**dotenv_values(root/".env"),**os.environ}
    exchange=ccxt.binanceusdm(dict(apiKey=env.get("BINANCE_API_KEY") or env.get("BINANCE_FUTURES_API_KEY"),
        secret=env.get("BINANCE_API_SECRET") or env.get("BINANCE_SECRET_KEY"),enableRateLimit=True,timeout=15000,
        options={"adjustForTimeDifference":True,"recvWindow":10000}))
    result=snapshot(exchange)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open("x",encoding="utf-8") as handle:
        json.dump(result,handle,indent=2,allow_nan=False)
    print(json.dumps(dict(status=result["status"],failures=result["failures"],path=str(args.output))))


if __name__=="__main__":
    main()
