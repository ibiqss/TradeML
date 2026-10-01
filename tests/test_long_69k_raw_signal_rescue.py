from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from analysis.strategy_factory import long_69k_raw_signal_rescue as rescue


def _events() -> pd.DataFrame:
    start = datetime(2025, 1, 1, tzinfo=timezone.utc)
    rows = []
    for offset in range(250):
        symbol = ("BTC", "ETH", "SOL")[offset % 3]
        signal_index = 1000 + offset
        signal_time = start + timedelta(hours=offset)
        rows.append(
            {
                "trade_id": f"{symbol}_sig{signal_index}_entry{signal_index + 5}",
                "symbol": symbol,
                "signal_time": signal_time.isoformat(),
                "parent_entry_time": (signal_time + timedelta(hours=5)).isoformat(),
                "parent_entry_price": 100.0 + offset,
                "parent_exit_time": (signal_time + timedelta(hours=52)).isoformat(),
                "parent_exit_reason": "MAX_TIME",
                "parent_net_return_bps": float(offset - 100),
                "signal_index": signal_index,
                "entry_index": signal_index + 5,
                "exit_index": signal_index + 52,
                "scheduled_exit_index": signal_index + 52,
            }
        )
    return pd.DataFrame(rows)


def _patch_generator(monkeypatch, events: pd.DataFrame, calls: list[str] | None = None) -> None:
    monkeypatch.setattr(
        rescue,
        "_validate_registration",
        lambda: {"registration_hash": "offline-test", "plan": {"experiment_id": "offline-test", "inputs": []}},
    )
    monkeypatch.setattr(rescue, "_validate_source_binding", lambda *args, **kwargs: None)
    monkeypatch.setattr(rescue.research_governance, "validate_report", lambda *args, **kwargs: {})

    def generate():
        if calls is not None:
            calls.append("generated")
        return events.copy(), {"offline": True}

    monkeypatch.setattr(rescue, "_generated_events", generate)


def test_pass_uses_raw_generator_before_comparison_csv_and_writes_bundle(tmp_path, monkeypatch) -> None:
    events = _events()
    source = tmp_path / "canonical.csv"
    events.to_csv(source, index=False)
    calls: list[str] = []
    _patch_generator(monkeypatch, events, calls)
    real_read_csv = rescue.pd.read_csv

    def read_csv(*args, **kwargs):
        calls.append("source")
        return real_read_csv(*args, **kwargs)

    monkeypatch.setattr(rescue.pd, "read_csv", read_csv)
    report = rescue.run(tmp_path / "out", source_csv=source)

    assert calls == ["generated", "source"]
    assert report["raw_reproduction"]["status"] == "PASS"
    assert report["parity"]["mismatch_count"] == 0
    assert report["counts"]["generated"] == 250
    assert report["entry_delay"]["generated"]["unique_delays"] == [5]
    assert report["overall"] == "RESEARCH_MORE"
    assert (tmp_path / "out" / "report.json").is_file()
    assert (tmp_path / "out" / "README.md").is_file()


def test_mismatch_fails_closed(tmp_path, monkeypatch) -> None:
    events = _events()
    source = tmp_path / "canonical.csv"
    events.to_csv(source, index=False)
    changed = events.copy()
    changed.loc[0, "parent_net_return_bps"] += 1.0
    _patch_generator(monkeypatch, changed)

    report = rescue.run(tmp_path / "out", source_csv=source)

    assert report["raw_reproduction"]["status"] == "FAIL"
    assert report["parity"]["status"] == "FAIL"
    assert report["parity"]["mismatch_count"] == 1
    assert report["overall"] == "RESEARCH_MORE"


def test_missing_comparison_source_fails_closed(tmp_path, monkeypatch) -> None:
    _patch_generator(monkeypatch, _events())

    report = rescue.run(tmp_path / "out", source_csv=tmp_path / "missing.csv")

    assert report["raw_reproduction"]["status"] == "FAIL"
    assert report["artifacts"]["comparison_source_csv"]["exists"] is False
    assert report["counts"]["comparison_source"] is None
    assert report["overall"] == "RESEARCH_MORE"


def test_independent_signal_is_always_not_validated(tmp_path, monkeypatch) -> None:
    events = _events()
    source = tmp_path / "canonical.csv"
    events.to_csv(source, index=False)
    _patch_generator(monkeypatch, events)

    report = rescue.run(tmp_path / "out", source_csv=source)

    assert report["raw_reproduction"]["status"] == "PASS"
    assert report["independent_signal"]["status"] == "NOT_VALIDATED"
    assert "not a second signal implementation" in report["independent_signal"]["reason"]


def test_real_delegator_blocks_comparison_reader(monkeypatch) -> None:
    def producer():
        return rescue.raw_parent._source_events()

    monkeypatch.setattr(rescue.raw_parent, "_generated_events", producer)

    with pytest.raises(RuntimeError, match="comparison ledger"):
        rescue._generated_events()


def test_io_guard_blocks_indirect_comparison_read(monkeypatch) -> None:
    comparison_path = rescue._resolve_archived_artifact(rescue.SOURCE_LEDGER)

    def producer():
        return comparison_path.read_text(encoding="utf-8")

    monkeypatch.setattr(rescue.raw_parent, "_generated_events", producer)

    with pytest.raises(RuntimeError, match="comparison ledger"):
        rescue._generated_events()


def test_registration_failure_precedes_generation(tmp_path, monkeypatch) -> None:
    generated: list[str] = []

    def fail_registration():
        raise ValueError("registration drift")

    def producer():
        generated.append("called")
        return _events(), {}

    monkeypatch.setattr(rescue, "_validate_registration", fail_registration)
    monkeypatch.setattr(rescue, "_generated_events", producer)

    with pytest.raises(ValueError, match="registration drift"):
        rescue.run(tmp_path / "out", source_csv=tmp_path / "missing.csv")
    assert generated == []


def test_unregistered_comparison_override_is_rejected_before_generation(tmp_path, monkeypatch) -> None:
    generated: list[str] = []

    def producer():
        generated.append("called")
        return _events(), {}

    monkeypatch.setattr(rescue, "_generated_events", producer)
    monkeypatch.setattr(
        rescue,
        "_validate_registration",
        lambda: {
            "registration_hash": "offline-canonical",
            "plan": {
                "baseline": {
                    "path": "archive/strategy_surface_overflow_20260903/long_69k_parent_reconstruction_ledger_20260831.csv",
                    "sha256": "6ba1353adaf3fdd8788fb446d42e4645f9f7e250fdc8d8b48b35cff4ba6606c9",
                }
            },
        },
    )

    with pytest.raises(ValueError, match="comparison source override"):
        rescue.run(tmp_path / "out", source_csv=tmp_path / "unregistered.csv")
    assert generated == []


def test_caller_supplied_registration_cannot_bypass_canonical_registration(monkeypatch) -> None:
    canonical = {"registration_hash": "canonical", "plan": {"experiment_id": "test", "inputs": []}}
    monkeypatch.setattr(rescue, "_validate_registration", lambda: canonical)

    with pytest.raises(ValueError, match="caller-supplied registration"):
        rescue.build_report(
            source_csv=rescue.SOURCE_LEDGER,
            registration={"registration_hash": "forged", "plan": {"experiment_id": "test", "inputs": []}},
        )


def test_run_validates_contract_even_with_test_override(tmp_path, monkeypatch) -> None:
    events = _events()
    source = tmp_path / "canonical.csv"
    events.to_csv(source, index=False)
    _patch_generator(monkeypatch, events)
    validations: list[dict] = []
    monkeypatch.setattr(rescue.research_governance, "validate_report", lambda report, root: validations.append(report))

    rescue.run(tmp_path / "out", source_csv=source)

    assert len(validations) == 1
