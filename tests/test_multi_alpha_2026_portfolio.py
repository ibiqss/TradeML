# -*- coding: utf-8 -*-

from analysis.strategy_factory.multi_alpha_2026_portfolio import (
    SPECS,
    build_report,
)


def test_frozen_specs_are_multi_coin_multi_family_and_report_is_honest():
    assert len({row["symbol"] for row in SPECS}) >= 2
    assert len({row["family"] for row in SPECS}) >= 2

    report, ledger = build_report()

    assert report["decision"] in {
        "MULTI_COIN_MULTI_ALPHA_2026_VALIDATED_RESEARCH_ONLY",
        "MULTI_ALPHA_RESEARCH_MORE",
    }
    assert report["failed_gates"] == [
        key for key, value in report["gates"].items() if not value
    ]
    if report["decision"] == "MULTI_COIN_MULTI_ALPHA_2026_VALIDATED_RESEARCH_ONLY":
        assert report["failed_gates"] == []
    assert not ledger.empty
