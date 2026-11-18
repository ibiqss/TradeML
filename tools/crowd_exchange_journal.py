"""Archive Binance's SOLUSDT execution records by UTC day, independently of the CROWD executor."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import crowd_live
from crowd_live import Binance, DAY, atomic_write


SYMBOL = "SOLUSDT"
SOURCES = {
    "fills": ("userTrades", "time", ("id",), "orderId side price qty quoteQty realizedPnl commission commissionAsset maker positionSide"),
    "orders": ("allOrders", "time", ("orderId",), "clientOrderId side type status origQty executedQty avgPrice price reduceOnly updateTime"),
    "stops": ("allAlgoOrders", "updateTime", ("algoId",), "clientAlgoId actualOrderId algoStatus orderType side closePosition triggerPrice workingType triggerTime createTime"),
    "income": ("income", "time", ("incomeType", "tranId"), "asset income tradeId"),
}
POSITION_FIELDS = "symbol positionSide positionAmt entryPrice markPrice unRealizedProfit leverage marginType".split()


def day_name(ms):
    return datetime.fromtimestamp(ms / 1000, timezone.utc).date().isoformat()


def get_rows(exchange, endpoint, **params):
    rows = exchange._call("GET", endpoint, dict(symbol=SYMBOL, **params), signed=True)
    if not isinstance(rows, list) or any(row.get("symbol") != SYMBOL for row in rows):
        raise ValueError(f"unexpected response from {endpoint}")
    return rows


def history(exchange, source, start, end):
    endpoint, clock, identity, other = SOURCES[source]
    rows = get_rows(exchange, "/fapi/v1/" + endpoint, startTime=start, endTime=end, limit=1000)
    if len(rows) >= 1000:
        # Each time range is inclusive. Never drop rows sharing the last timestamp of a page.
        if start == end:
            raise ValueError(f"{source}: one millisecond exceeds the page limit")
        mid = (start + end) // 2
        return history(exchange, source, start, mid) + history(exchange, source, mid + 1, end)
    fields = ("symbol", clock, *identity, *other.split())
    result = []
    for row in rows:
        # Ordinarily allOrders selects by creation and allAlgoOrders by last update.
        # Keep both clocks when an exchange order spans midnight.
        clocks = [int(row[clock])]
        if source in ("orders", "stops"):
            clocks.append(int(row.get("createTime", row.get("updateTime", row[clock]))))
        if not any(start <= stamp <= end for stamp in clocks) or any(row.get(k) is None for k in identity):
            raise ValueError(f"{source}: unexpected timestamp or missing identity")
        result.append({k: row[k] for k in fields if k in row})
    return result


def executor_observation(live):
    state = json.loads((live / "status.json").read_text())
    coin = state.get("coins", {}).get("SOL", {})
    return dict(last_run={k: state[k] for k in ("now", "mode", "leg", "day", "killed", "equity", "peak") if k in state},
                sol={k: coin[k] for k in ("phase", "target", "held", "P", "w", "sigma", "why", "stop_cid", "stop_trigger") if k in coin},
                observed_config={k: os.getenv("CROWD_LIVE_" + k) for k in ("LEG", "SYMBOLS", "LEVERAGE", "SCALE", "EQUITY_CAP", "KILL_DD")},
                installed_executor_sha256=hashlib.sha256(Path(crowd_live.__file__).read_bytes()).hexdigest())


def collect(exchange, out, since, now, wall_ms, context=None):
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = out / "status.json"
    status = json.loads(checkpoint.read_text()) if checkpoint.exists() else {}
    if status and (status["since_ms"] != since or status["symbol"] != SYMBOL):
        raise ValueError("journal scope changed")
    if now < max(since, status.get("through_ms", since)):
        raise ValueError("journal clock moved backwards")
    last = status.get("through_ms", since)
    first_day = max(since // DAY, last // DAY - 1)
    pending_days = set(status.get("pending_days", []))
    days = sorted(pending_days | set(range(first_day, now // DAY + 1)))
    for day in days:
        start, end = max(since, day * DAY), min(now, (day + 1) * DAY - 1)
        path = out / (day_name(start) + ".json")
        book = json.loads(path.read_text()) if path.exists() else {}
        previous_cutoff = book.get("through_ms", start)
        # Binance can omit cancelled, unfilled orders after three days. A later backfill
        # cannot certify their absence, even if the API returns a successful empty list.
        if now - previous_cutoff >= 3 * DAY and previous_cutoff < end:
            book["order_history_may_be_incomplete"] = True
        book.update(symbol=SYMBOL, from_ms=start, through_ms=end)
        for source, (_, clock, identity, _) in SOURCES.items():
            records = {tuple(r[k] for k in identity): r for r in book.get(source, [])}
            for r in history(exchange, source, start, end):
                records[tuple(r[k] for k in identity)] = r
            book[source] = sorted(records.values(), key=lambda r: (r[clock], *(r[k] for k in identity)))
        # Regular orders may be selected by creation day. Algo updates are returned in
        # the update-day window, including cancellation of a stop created yesterday.
        resting = any(r["status"] in ("NEW", "PARTIALLY_FILLED") for r in book["orders"])
        if resting:
            pending_days.add(day)
        else:
            pending_days.discard(day)
        if day == now // DAY:
            sampling_started = wall_ms()
            pos = get_rows(exchange, "/fapi/v2/positionRisk")
            orders = get_rows(exchange, "/fapi/v1/openOrders")
            stops = get_rows(exchange, "/fapi/v1/openAlgoOrders")
            if not pos:
                raise ValueError("missing position response")
            # These three reads are consecutive, not an exchange-atomic snapshot.
            sample = dict(from_ms=sampling_started, observed_ms=wall_ms(), history_through_ms=now,
                          positions=[{k: r[k] for k in POSITION_FIELDS if k in r} for r in pos],
                          open_orders=[r["orderId"] for r in orders],
                          open_stops=[{k: r[k] for k in ("algoId", "clientAlgoId", "side", "triggerPrice", "closePosition", "algoStatus") if k in r} for r in stops])
            if context is not None:
                sample["executor"] = context()
            samples = book.setdefault("observations", [])
            if not samples or samples[-1]["history_through_ms"] != now:
                samples.append(sample)
        atomic_write(path, json.dumps(book, separators=(",", ":")))
    atomic_write(checkpoint, json.dumps(dict(symbol=SYMBOL, since_ms=since, through_ms=now,
                                             pending_days=sorted(pending_days))))


def main():
    import fcntl  # production cron/systemd host

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--since", required=True, help="UTC start of this live account's journal")
    args = ap.parse_args()
    since = datetime.fromisoformat(args.since.replace("Z", "+00:00"))
    if since.tzinfo is None or os.environ.get("CROWD_LIVE_MODE") != "live":
        raise SystemExit("UTC timestamp and live account configuration required")
    exchange = Binance("https://fapi.binance.com", os.environ["BINANCE_API_KEY"], os.environ["BINANCE_API_SECRET"])
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        exchange.sync_time()
        def server_ms():
            return int(time.time() * 1000) + exchange.offset
        now = server_ms()
        collect(exchange, args.out, int(since.timestamp() * 1000), now, server_ms,
                lambda: executor_observation(args.out.parent))
        print(f"{SYMBOL} history through {now}")


if __name__ == "__main__":
    main()
