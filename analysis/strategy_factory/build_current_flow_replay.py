"""Build an explicit 1h flow input for a current frozen replay.

The server market snapshot stores verified ``flow_1h`` aggregates rather than
raw aggTrade rows.  This utility keeps that distinction in the manifest and
never overwrites the canonical historical microstructure archive.  The
backtest only consumes the seven large-flow/quote-volume fields used by the
frozen reference features.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sqlite3

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
SYMBOLS = ("BTC", "ETH", "SOL")
REQUIRED = (
    "agg_trade_quote_volume",
    "agg_large_buy_quote_10k",
    "agg_large_sell_quote_10k",
    "agg_large_delta_quote_10k",
    "agg_large_buy_quote_50k",
    "agg_large_sell_quote_50k",
    "agg_large_delta_quote_50k",
)


def sha256(path: Path) -> str:
    return hashlib.file_digest(path.open("rb"), "sha256").hexdigest()


def _read_server(path: Path, symbol: str) -> pd.DataFrame:
    rows = []
    with sqlite3.connect(path) as connection:
        query = "SELECT event_time, first_received_at, payload FROM market_evidence WHERE kind = 'flow_1h' AND symbol = ? ORDER BY event_time"
        for event_time, received, payload in connection.execute(query, (f"{symbol}USDT",)):
            item = json.loads(payload)
            item["timestamp"] = event_time
            item["first_received_at"] = received
            rows.append(item)
    if not rows:
        raise ValueError(f"server snapshot has no flow_1h rows for {symbol}")
    value = pd.DataFrame(rows)
    value["timestamp"] = pd.to_datetime(value["timestamp"], utc=True)
    # The server collector stores the two signed large-flow deltas as a
    # deterministic buy-minus-sell derivation rather than duplicating them in
    # the payload.  Record the derived values in the replay input; this is not
    # an imputation and uses no future data.
    for threshold in ("10k", "50k"):
        delta = f"agg_large_delta_quote_{threshold}"
        if delta not in value.columns:
            buy = f"agg_large_buy_quote_{threshold}"
            sell = f"agg_large_sell_quote_{threshold}"
            if buy in value.columns and sell in value.columns:
                value[delta] = pd.to_numeric(value[buy], errors="coerce") - pd.to_numeric(value[sell], errors="coerce")
    missing = [column for column in REQUIRED if column not in value.columns]
    if missing:
        raise ValueError(f"server flow_1h missing required columns for {symbol}: {missing}")
    return value[["timestamp", *REQUIRED]].drop_duplicates("timestamp", keep="last").sort_values("timestamp")


def _read_local(path: Path, symbol: str) -> pd.DataFrame:
    value = pd.read_parquet(path / f"{symbol}USDT_aggtrades_1h.parquet")
    value["timestamp"] = pd.to_datetime(value["timestamp"], utc=True)
    missing = [column for column in REQUIRED if column not in value.columns]
    if missing:
        raise ValueError(f"canonical flow archive missing required columns for {symbol}: {missing}")
    return value[["timestamp", *REQUIRED]].drop_duplicates("timestamp", keep="last").sort_values("timestamp")


def build(server_db: Path, canonical_dir: Path, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=False)
    manifest = {
        "schema_version": "reference_flow_replay_v1",
        "source_contract": "canonical aggtrades_1h prefix plus verified server market_evidence.flow_1h tail",
        "raw_aggtrade_claim": False,
        "feature_contract": list(REQUIRED),
        "server_snapshot": {"path": str(server_db.relative_to(ROOT)).replace("\\", "/"), "sha256": sha256(server_db)},
        "symbols": {},
    }
    for symbol in SYMBOLS:
        local = _read_local(canonical_dir, symbol)
        server = _read_server(server_db, symbol)
        merged = pd.concat([local, server], ignore_index=True).drop_duplicates("timestamp", keep="last").sort_values("timestamp")
        output = output_dir / f"{symbol}USDT_aggtrades_1h.parquet"
        merged.to_parquet(output, index=False)
        expected = pd.date_range(merged["timestamp"].min(), merged["timestamp"].max(), freq="1h", tz="UTC")
        actual = pd.DatetimeIndex(merged["timestamp"])
        gaps = expected.difference(actual)
        manifest["symbols"][symbol] = {
            "rows_canonical": int(len(local)),
            "rows_server": int(len(server)),
            "rows_output": int(len(merged)),
            "canonical_end": local["timestamp"].max().isoformat(),
            "server_start": server["timestamp"].min().isoformat(),
            "output_end": merged["timestamp"].max().isoformat(),
            "gap_count": int(len(gaps)),
            "gaps": [item.isoformat() for item in gaps[:48]],
            "output_sha256": sha256(output),
        }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server-db", default="analysis/input/server_market_20260919.sqlite3")
    parser.add_argument("--canonical-dir", default="data/microstructure")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    def rooted(value: str) -> Path:
        path = Path(value)
        return (ROOT / path if not path.is_absolute() else path).resolve()

    manifest = build(rooted(args.server_db), rooted(args.canonical_dir), rooted(args.output_dir))
    print(manifest)


if __name__ == "__main__":
    main()
