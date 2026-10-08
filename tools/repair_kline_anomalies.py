"""Repair Binance kline anomalies inside a data SNAPSHOT (never canonical files).

Binance's own 1h and 5m klines disagree for a few hours (e.g. 2024-10-28
20:00-21:00 UTC: the 1h bar covers only part of the hour; 2023-11-10 15:00
SOL: a 5m bar is short). The 5m stop model requires 12 subbars that aggregate
exactly to the hourly bar, so such hours block execution.

Ground truth is the raw Data Vision aggTrades tape. For every mismatched hour
the 1h bar and its 5m bars are rebuilt from trades; only rows that differ from
the trades are replaced. The rebuild must reproduce the side that was already
consistent, otherwise the hour is left UNRESOLVED and untouched.

Mark 5m gaps (mark feed outage while trading continued, e.g. 2023-11-10
03:40-04:00 UTC) are filled flat: at the last known mark, or at the hour's
registered 1h mark open for an hour-opening bar. A fill is kept only if the
filled hour aggregates exactly to Binance's own hourly mark bar.

Every change is written to corrections.json with old/new values and the
SHA-256 of the trade archive used.

Usage: python tools/repair_kline_anomalies.py SNAPSHOT_DIR AGGTRADES_ZIP_DIR [--since 2023-09-01]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.historical_schema import enrich_frame  # noqa: E402

PRICE = ["open", "high", "low", "close"]
FLOW = ["volume", "quote_volume", "num_trades", "taker_buy_volume", "taker_sell_volume",
        "taker_buy_quote_volume", "taker_sell_quote_volume"]


def indexed(path):
    table = pd.read_parquet(path)
    return table, pd.DatetimeIndex(pd.to_datetime(table["timestamp"], utc=True))


def aggregate(five):
    g = five.resample("h")
    out = pd.concat([g["open"].first(), g["high"].max(), g["low"].min(), g["close"].last(),
                     g[[c for c in FLOW if c in five.columns]].sum()], axis=1)
    return out, g.size()


def differs(a, b):
    return {c for c in a.index if not math.isclose(float(a[c]), float(b[c]), rel_tol=1e-9, abs_tol=1e-9)}


def material(stored, truth):
    """Wrong beyond Binance's 5m boundary attribution noise.

    Klines and the aggTrades tape occasionally place a few trades in the
    adjacent 5m bar (observed: <=0.02% of volume, a few trades, one tick of
    open/close). A bar is materially wrong when volume or trade count is off
    by more than 0.5% or a price is off by more than 1e-4 relative.
    """
    for c in ("volume", "num_trades"):
        if c in stored.index and abs(float(stored[c]) - float(truth[c])) > 0.005 * max(abs(float(truth[c])), 1.0):
            return True
    return any(abs(float(stored[c]) - float(truth[c])) > 1e-4 * abs(float(truth[c])) for c in PRICE)


def one_hour(bars):
    out = bars[[c for c in FLOW if c in bars.columns]].sum()
    for c, value in (("open", bars.open.iloc[0]), ("high", bars.high.max()), ("low", bars.low.min()), ("close", bars.close.iloc[-1])):
        out[c] = value
    return out[[c for c in PRICE + FLOW if c in out.index]]


def bars_from_trades(trades, start, freq):
    w = trades.loc[start: start + pd.Timedelta(minutes=59, seconds=59, milliseconds=999)]
    taker_buy = ~w["maker"]
    w = w.assign(quote=w.price * w.qty, n=w["last"] - w["first"] + 1,
                 buy=w.qty.where(taker_buy, 0.0), buyq=(w.price * w.qty).where(taker_buy, 0.0))
    g = w.resample(freq, origin=start)
    out = pd.DataFrame(dict(open=g.price.first(), high=g.price.max(), low=g.price.min(), close=g.price.last(),
                            volume=g.qty.sum(), quote_volume=g.quote.sum(), num_trades=g.n.sum(),
                            taker_buy_volume=g.buy.sum(), taker_buy_quote_volume=g.buyq.sum()))
    out["taker_sell_volume"] = out.volume - out.taker_buy_volume
    out["taker_sell_quote_volume"] = out.quote_volume - out.taker_buy_quote_volume
    return out


def load_trades(zip_path):
    with zipfile.ZipFile(zip_path) as archive:
        table = pd.read_csv(archive.open(archive.namelist()[0]), header=None, low_memory=False)
    if not str(table.iloc[0, 0]).isdigit():
        table = table.iloc[1:]
    table.columns = ["id", "price", "qty", "first", "last", "time", "maker"]
    table = table.astype(dict(price=float, qty=float, first="int64", last="int64", time="int64"))
    table["maker"] = table["maker"].astype(str).str.lower().eq("true")
    table.index = pd.to_datetime(table["time"], unit="ms", utc=True)
    return table.sort_index()


DERIVED = ["taker_sell_volume", "taker_sell_quote_volume", "taker_buy_ratio", "delta_volume", "delta_ratio"]


def replace_rows(table, index, stamps, values, label, corrections, source):
    """Replace only the given rows; derived flow columns are recomputed for
    those rows alone, so untouched rows keep their exact stored bytes."""
    cols = [c for c in PRICE + FLOW if c in table.columns]
    for stamp in stamps:
        position = index.get_loc(stamp)
        before = {c: float(table.iloc[position][c]) for c in cols + [d for d in DERIVED if d in table.columns]}
        for c in cols:
            table.iat[position, table.columns.get_loc(c)] = table[c].dtype.type(values.loc[stamp, c])
        derived = enrich_frame(table.iloc[[position]])
        for c in DERIVED:
            if c in table.columns:
                table.iat[position, table.columns.get_loc(c)] = table[c].dtype.type(derived[c].iloc[0])
        corrections.append(dict(file=label, timestamp=stamp.isoformat(), source=source, before=before,
                                after={c: float(table.iloc[position][c]) for c in before}))


def repair_trades(snapshot, symbol, since, zips, corrections, unresolved):
    p1, p5 = snapshot / f"historical/{symbol}USDT_1h.parquet", snapshot / f"historical/{symbol}USDT_5m.parquet"
    t1, i1 = indexed(p1)
    t5, i5 = indexed(p5)
    five = t5.set_index(i5)
    agg, counts = aggregate(five[PRICE + [c for c in FLOW if c in five.columns]])
    hourly = t1.set_index(i1)
    common = agg.index[(counts == 12) & (agg.index >= since)].intersection(hourly.index)
    cols = PRICE + [c for c in FLOW if c in five.columns]
    bad = [h for h in common if differs(agg.loc[h, cols], hourly.loc[h, cols])]
    changed = False
    for hour in bad:
        day = hour.strftime("%Y-%m-%d")
        zip_path = zips / f"{symbol}USDT-aggTrades-{day}.zip"
        if not zip_path.exists():
            unresolved.append(dict(symbol=symbol, hour=hour.isoformat(), kind="trade", reason="aggTrades archive not available"))
            continue
        source = dict(archive=zip_path.name, sha256=hashlib.sha256(zip_path.read_bytes()).hexdigest())
        trades = load_trades(zip_path)
        true1 = bars_from_trades(trades, hour, "1h")
        true5 = bars_from_trades(trades, hour, "5min")
        if len(true5) != 12 or true5[cols].isna().any().any() or true1[cols].isna().any().any():
            unresolved.append(dict(symbol=symbol, hour=hour.isoformat(), kind="trade", reason="trade tape has an empty 5m interval"))
            continue
        stored5 = five.loc[hour: hour + pd.Timedelta(minutes=55), cols]
        bad5 = [s for s in true5.index if material(stored5.loc[s], true5.loc[s])]
        repaired = stored5.copy()
        repaired.loc[bad5, cols] = true5.loc[bad5, cols].to_numpy()
        merged = one_hour(repaired)
        bad1 = material(hourly.loc[hour, cols], true1.loc[hour, cols])
        if not bad5 and not bad1:
            unresolved.append(dict(symbol=symbol, hour=hour.isoformat(), kind="trade",
                                   reason="only boundary-attribution noise; left untouched"))
            continue
        if bad1 and material(merged, true1.loc[hour, cols]):
            unresolved.append(dict(symbol=symbol, hour=hour.isoformat(), kind="trade",
                                   reason="repaired 5m bars still disagree materially with the trade tape"))
            continue
        if not bad1 and differs(merged[PRICE], hourly.loc[hour, PRICE]):
            unresolved.append(dict(symbol=symbol, hour=hour.isoformat(), kind="trade",
                                   reason="repaired 5m bars do not aggregate exactly to the sound 1h bar"))
            continue
        if bad5:
            replace_rows(t5, i5, bad5, true5, p5.relative_to(ROOT).as_posix(), corrections, source)
        if bad1:
            # The 1h bar becomes the exact aggregate of the (repaired) 5m bars,
            # so both series agree; the trade tape only validates it above.
            replace_rows(t1, i1, [hour], merged.to_frame(hour).T, p1.relative_to(ROOT).as_posix(), corrections, source)
        changed = True
    if changed:
        for table, path in ((t1, p1), (t5, p5)):
            tmp = path.with_suffix(".repair.tmp.parquet")
            table.to_parquet(tmp, index=False)
            tmp.replace(path)
    return len(bad)


def repair_mark(snapshot, symbol, since, corrections, unresolved):
    p5, p1 = snapshot / f"futures_context/{symbol}USDT_mark_price_5m.parquet", snapshot / f"futures_context/{symbol}USDT_mark_price_1h.parquet"
    t5, i5 = indexed(p5)
    t1, i1 = indexed(p1)
    mark5 = t5.set_index(i5)[PRICE].astype(float)
    mark1 = t1.set_index(i1)[PRICE].astype(float)
    _, trade_index = indexed(snapshot / f"historical/{symbol}USDT_5m.parquet")
    expected = trade_index[(trade_index >= since) & (trade_index <= mark5.index[-1])]
    missing = expected.difference(mark5.index)
    fills = {}
    for stamp in missing:  # ascending, so a run of missing bars chains forward
        hour, prev = stamp.floor("h"), stamp - pd.Timedelta(minutes=5)
        if stamp == hour and hour in mark1.index:
            value = mark1.loc[hour, "open"]   # Binance's own hourly bar opens here
        elif prev in fills:
            value = fills[prev]
        elif prev in mark5.index:
            value = mark5.loc[prev, "close"]  # mark frozen at the last published value
        else:
            value = None
        if value is None:
            unresolved.append(dict(symbol=symbol, interval=stamp.isoformat(), kind="mark", reason="no anchor for flat fill"))
            continue
        fills[stamp] = float(value)
    if not fills:
        return 0
    filled = pd.concat([mark5, pd.DataFrame({c: list(fills.values()) for c in PRICE}, index=pd.DatetimeIndex(list(fills)))]).sort_index()
    for hour in sorted({s.floor("h") for s in fills}):
        bars = filled.loc[hour: hour + pd.Timedelta(minutes=55)]
        got = pd.Series(dict(open=bars.open.iloc[0], high=bars.high.max(), low=bars.low.min(), close=bars.close.iloc[-1]))
        if len(bars) != 12 or hour not in mark1.index or differs(got, mark1.loc[hour]):
            unresolved.append(dict(symbol=symbol, hour=hour.isoformat(), kind="mark", reason="flat fill does not reproduce Binance 1h mark"))
            return 0
    rows = pd.DataFrame({"timestamp": [s.tz_convert(None) if t5["timestamp"].dt.tz is None else s for s in fills],
                         **{c: list(fills.values()) for c in PRICE}})
    for c in t5.columns:
        if c not in rows.columns:
            rows[c] = t5[c].iloc[0] if c == "symbol" else float("nan")
    out = (pd.concat([t5, rows[t5.columns]], ignore_index=True).sort_values("timestamp")
           .reset_index(drop=True).astype(t5.dtypes.to_dict()))  # keep the stored column types
    tmp = p5.with_suffix(".repair.tmp.parquet")
    out.to_parquet(tmp, index=False)
    tmp.replace(p5)
    for stamp, value in fills.items():
        corrections.append(dict(file=p5.relative_to(ROOT).as_posix(), timestamp=stamp.isoformat(),
                                source="flat fill during mark-feed outage; hour verified equal to Binance 1h mark",
                                before=None, after={c: value for c in PRICE}))
    return len(fills)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("snapshot")
    parser.add_argument("zips")
    parser.add_argument("--since", default="2023-09-01")
    parser.add_argument("--symbols", nargs="+", default=["BTC", "ETH", "SOL"])
    args = parser.parse_args()
    snapshot, zips = (ROOT / args.snapshot).resolve(), Path(args.zips)
    snapshot.relative_to((ROOT / "data/snapshots").resolve())
    since = pd.Timestamp(args.since, tz="UTC")
    corrections, unresolved, summary = [], [], {}
    for symbol in args.symbols:
        summary[symbol] = dict(trade_hours_mismatched=repair_trades(snapshot, symbol, since, zips, corrections, unresolved),
                               mark_intervals_filled=repair_mark(snapshot, symbol, since, corrections, unresolved))
    record = dict(schema_version="snapshot_kline_corrections_v1", created_at=datetime.now(timezone.utc).isoformat(),
                  since=args.since, summary=summary, unresolved=unresolved, corrections=corrections)
    target = snapshot / "corrections.json"
    previous = json.loads(target.read_text(encoding="utf-8")) if target.exists() else None
    if previous:
        record["previous_runs"] = previous.get("previous_runs", []) + [{k: previous[k] for k in ("created_at", "since", "summary", "unresolved")}]
        record["corrections"] = previous["corrections"] + corrections
    target.write_text(json.dumps(record, indent=1), encoding="utf-8")
    print(json.dumps(dict(summary=summary, unresolved=unresolved, corrections=len(corrections)), indent=1))


if __name__ == "__main__":
    main()
