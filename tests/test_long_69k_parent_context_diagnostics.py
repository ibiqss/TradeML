from analysis.strategy_factory.long_69k_parent_context_diagnostics import build_report


def test_context_diagnostics_is_frozen_reference_and_train_calibrated() -> None:
    report = build_report()
    assert report["reference"]["trades"] == 250
    assert report["decision"]["status"] == "DIAGNOSTIC_ONLY"
    assert report["feature_reports"]
    assert all(item["calibration"] == "train_only_quintiles" for item in report["feature_reports"])
