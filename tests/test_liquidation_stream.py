# -*- coding: utf-8 -*-

import json
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

from data.liquidation_stream import (  # noqa: E402
    QUALITY,
    aggregate_force_orders,
    build_force_order_context,
)


def _record(*, event_id: str, side: str, timestamp: int, qty: str, price: str):
    return {
        "event_id": event_id,
        "payload": {
            "e": "forceOrder",
            "E": timestamp,
            "o": {"s": "SOLUSDT", "S": side, "T": timestamp, "q": qty, "ap": price},
        },
    }


def test_force_order_side_semantics_and_deduplication():
    sell = _record(event_id="a", side="SELL", timestamp=1_700_000_000_000, qty="2", price="100")
    buy = _record(event_id="b", side="BUY", timestamp=1_700_000_010_000, qty="1", price="90")
    bars = aggregate_force_orders([sell, sell, buy], symbol="SOL", timeframe="5m")

    assert len(bars) == 1
    row = bars.iloc[0]
    assert row["force_order_event_count"] == 2
    assert row["long_liquidation_quote"] == pytest.approx(200.0)
    assert row["short_liquidation_quote"] == pytest.approx(90.0)
    assert row["liquidation_net_quote"] == pytest.approx(-110.0)
    assert row["source_quality"] == QUALITY


def test_archive_builder_reads_symbol_scoped_and_legacy_files(tmp_path: Path):
    force_root = tmp_path / "archive" / "forceOrder"
    symbol_root = force_root / "SOLUSDT"
    symbol_root.mkdir(parents=True)
    first = _record(event_id="a", side="SELL", timestamp=1_700_000_000_000, qty="2", price="100")
    second = _record(event_id="b", side="BUY", timestamp=1_700_000_010_000, qty="1", price="90")
    (symbol_root / "2023-11-14.jsonl").write_text(json.dumps(first) + "\n", encoding="utf-8")
    (force_root / "2023-11-14.jsonl").write_text(json.dumps(second) + "\n", encoding="utf-8")

    report = build_force_order_context(
        archive_root=tmp_path / "archive",
        output_root=tmp_path / "output",
        symbol="SOL",
        timeframe="5m",
    )

    assert report["input_records"] == 2
    assert report["event_bars"] == 1
    assert Path(report["output_path"]).exists()
