from analysis.strategy_factory.long_69k_parent_contract_audit import (
    EXPECTED_PARENT_NET_BPS,
    EXPECTED_PARENT_TRADES,
    SELECTED_VARIANT,
    build_report,
)


def test_parent_contract_audit_pins_selected_reference() -> None:
    report = build_report()
    assert report["selected_variant"] == SELECTED_VARIANT
    assert report["frozen_parent"]["metrics"]["trade_count"] == EXPECTED_PARENT_TRADES
    assert abs(report["frozen_parent"]["metrics"]["net_return_bps"] - EXPECTED_PARENT_NET_BPS) <= 1e-5
    assert report["wallet_reference"]["core_trade_count_matches"] is True
    assert report["wallet_reference"]["core_bps_matches"] is True


def test_parent_contract_audit_surfaces_parent_reconstruction_gap() -> None:
    report = build_report()
    assert report["contract_completeness"]["parent_signal_generator"] == "LEGACY_RECONSTRUCTED_PARITY_PASS"
    assert report["reconstruction"]["parity_pass"] is True
    assert report["decision"]["status"] == "PARENT_BLUEPRINT_COMPLETION_REQUIRED"
