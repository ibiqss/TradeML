import pandas as pd

from data.market_data_coverage import SourceSpec, _inspect, audit


def test_current_coverage_reports_real_gaps_instead_of_zero(tmp_path):
    path = tmp_path / "flow.parquet"
    pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                ["2026-08-20 00:00:00", "2026-08-20 02:00:00"]
            )
        }
    ).to_parquet(path, index=False)

    row = _inspect(
        SourceSpec("flow", path, "timestamp", "1h"),
        start=pd.Timestamp("2026-08-20 00:00:00"),
        end=pd.Timestamp("2026-08-20 02:00:00"),
    )

    assert row["missing_rows"] == 1
    assert row["missing_preview"] == ["2026-08-20T01:00:00"]
    assert row["status"] == "FAIL"


def test_liquidation_teacher_is_never_current_or_zero_filled(tmp_path):
    path = tmp_path / "liquidation.parquet"
    pd.DataFrame(
        {"timestamp": pd.to_datetime(["2024-10-14 05:00:00"])}
    ).to_parquet(path, index=False)

    row = _inspect(
        SourceSpec(
            "liquidation",
            path,
            "timestamp",
            "1h",
            role="historical_teacher_event_sparse",
            required=False,
        ),
        start=pd.Timestamp("2026-02-21"),
        end=pd.Timestamp("2026-08-20"),
    )

    assert row["status"] == "TEACHER_ONLY"
    assert row["current_window_rows"] == 0
    assert "absence is not zero" in row["warning"]


def test_audit_window_is_exact_days_without_inclusive_extra_bar(tmp_path):
    report = audit(
        symbols=[],
        days=1,
        as_of="2026-08-20 23:55:00",
        root=tmp_path,
    )

    assert report["window"]["start_exclusive"] == "2026-08-19T23:55:00"
    assert report["window"]["end_inclusive"] == "2026-08-20T23:55:00"
    assert pd.Timestamp(report["window"]["start"]).ceil("5min") == pd.Timestamp(
        "2026-08-20 00:00:00"
    )


def test_scheduled_timestamp_jitter_is_aligned_before_window_filter(tmp_path):
    path = tmp_path / "funding.parquet"
    pd.DataFrame(
        {"timestamp": pd.to_datetime(["2026-08-20 08:00:00.004", "2026-08-20 16:00:00.005"])}
    ).to_parquet(path, index=False)

    row = _inspect(
        SourceSpec("funding", path, "timestamp", "8h"),
        start=pd.Timestamp("2026-08-20 08:00:00"),
        end=pd.Timestamp("2026-08-20 16:00:00"),
    )

    assert row["missing_rows"] == 0
    assert row["status"] == "PASS"
