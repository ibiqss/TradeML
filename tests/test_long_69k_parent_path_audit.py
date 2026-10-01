from analysis.strategy_factory.long_69k_parent_path_audit import (
    EXPECTED_NET_BPS,
    EXPECTED_TRADES,
    build_report,
)


def test_parent_path_audit_preserves_frozen_reference() -> None:
    report, paths = build_report()
    assert len(paths) == EXPECTED_TRADES
    assert abs(report["parent_summary"]["net_return_bps"] - EXPECTED_NET_BPS) <= 1e-5
    assert report["lineage_checks"]["entry_delay_exact_n_plus_5"] == EXPECTED_TRADES


def test_parent_path_audit_labels_future_path_fields_diagnostic_only() -> None:
    report, paths = build_report()
    assert report["decision"]["status"] == "DIAGNOSTIC_READY_NOT_A_STRATEGY_CHANGE"
    assert "diagnostic_mfe_bps" in report["lineage_checks"]["diagnostic_only_fields"]
    assert {"WIN", "LOSS"}.issubset(set(paths["outcome"]))
