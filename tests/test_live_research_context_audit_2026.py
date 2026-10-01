from datetime import datetime, timezone

import pandas as pd

from analysis.strategy_factory.live_research_context_audit_2026 import (
    REQUIRED_BY_SYMBOL,
    build_report,
    context_is_fresh,
)


def test_required_by_symbol_includes_btc_shadow_columns() -> None:
    assert "perp_agg_delta_ratio" in REQUIRED_BY_SYMBOL["BTC"]
    assert "spot_agg_delta_ratio" in REQUIRED_BY_SYMBOL["BTC"]
    assert "premium_z96" in REQUIRED_BY_SYMBOL["BTC"]


def test_build_report_schema_for_single_symbol() -> None:
    report = build_report(symbols=("BTC",))

    assert report["research_only"] is True
    assert report["live_promotion"] is False
    assert report["summary"]["symbols_checked"] == 1
    assert report["symbols"][0]["symbol"] == "BTC"


def test_context_freshness_blocks_stale_source_data():
    fresh, age_hours = context_is_fresh(
        pd.Timestamp("2026-01-01 00:00:00"),
        now=datetime(2026, 1, 1, 4, tzinfo=timezone.utc),
        max_age_hours=3,
    )

    assert fresh is False
    assert age_hours == 4.0
