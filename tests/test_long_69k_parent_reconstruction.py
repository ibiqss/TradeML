import pandas as pd
import pytest

from analysis.strategy_factory import long_69k_parent_reconstruction as reconstruction
from analysis.strategy_factory.long_69k_parent_reconstruction import (
    EXPECTED_NET_BPS,
    EXPECTED_TRADES,
    build_report,
)
from analysis.strategy_factory.long_69k_raw_strategy_manifest import build_manifest


@pytest.fixture
def frozen_reconstruction(tmp_path, monkeypatch):
    """Comparator fixture, not an authoritative raw-signal replay or re-freeze."""
    monkeypatch.setattr(reconstruction, "ROOT", tmp_path)
    for name in ("SOURCE_LEDGER", "COMBO_DEFAULT", "RAW_REFERENCE_REPORT", "REGIME_MIX_REPORT"):
        monkeypatch.setattr(reconstruction, name, tmp_path / (name.lower() + ".csv"))
    rows = [{
        "trade_id": f"SOL_sig{i}_entry{i+1}", "symbol": "SOL",
        "signal_time": "2024-01-01T00:00:00+00:00",
        "parent_entry_time": "2024-01-01T01:00:00+00:00", "parent_entry_price": 100.0,
        "parent_exit_time": "2024-01-01T02:00:00+00:00", "parent_exit_reason": "MAX_TIME",
        "parent_net_return_bps": 100.0 if i < EXPECTED_TRADES - 1 else EXPECTED_NET_BPS - 100.0 * (EXPECTED_TRADES - 1),
        "signal_index": i, "entry_index": i + 1, "exit_index": i + 2,
    } for i in range(EXPECTED_TRADES)]
    source = pd.DataFrame(rows).sort_values("trade_id", kind="stable").reset_index(drop=True)
    source.to_csv(reconstruction.SOURCE_LEDGER, index=False)
    monkeypatch.setattr(reconstruction, "_generated_events", lambda: (source.copy(), {}))
    return source


def test_reconstruction_matches_pinned_parent_event_by_event(frozen_reconstruction) -> None:
    report, ledger = build_report()
    assert report["status"] == "PARENT_PARITY_PASS"
    assert len(ledger) == EXPECTED_TRADES
    assert abs(report["actual"]["generated_net_return_bps"] - EXPECTED_NET_BPS) <= 1e-5
    assert report["parity"]["mismatch_count"] == 0


def test_69k_uses_raw_parent_not_pyramid_comparison(frozen_reconstruction) -> None:
    report, _ = build_report()
    source = report["source"]
    assert source["source_kind"] == "canonical_raw_parent_ledger"
    assert "asymmetric_pyramid" not in source["selected_ledger"]
    assert source["selected_ledger"] == reconstruction.SOURCE_LEDGER.name


@pytest.mark.parametrize("field", ["parent_exit_time", "parent_entry_price", "parent_net_return_bps", "missing", "extra"])
def test_historical_reconstruction_drift_cannot_be_refrozen_to_pass(frozen_reconstruction, monkeypatch, field):
    generated = frozen_reconstruction.copy()
    if field == "missing":
        generated = generated.iloc[:-1].copy()
    elif field == "extra":
        extra = generated.iloc[:1].copy()
        extra["trade_id"] = "EXTRA"
        generated = pd.concat([generated, extra], ignore_index=True)
    elif field == "parent_exit_time":
        generated.loc[0, field] = "2024-01-01T03:00:00+00:00"
    else:
        generated.loc[0, field] += 1.0
    monkeypatch.setattr(reconstruction, "_generated_events", lambda: (generated, {}))
    report, _ = build_report()
    assert report["status"] == "NON_COMPARABLE"
    assert report["parity"]["pass"] is False
    assert report["parity"]["mismatch_count"] > 0
    assert report["expected"] == {"trades": EXPECTED_TRADES, "net_return_bps": EXPECTED_NET_BPS}
    assert report["shadow_bundle_generation"] is False
    assert report["live_promotion"] is False


def test_69k_regime_attribution_is_sideways_plus_transition() -> None:
    manifest = build_manifest()
    summary = {item["regime"]: item for item in manifest["regime_attribution"]["summary"]}
    assert manifest["regime_attribution"]["trade_count"] == 250
    assert abs(summary["SIDEWAYS_LOWVOL"]["net_bps"] - 57046.65099236498) <= 1e-6
    assert abs(summary["TRANSITION"]["net_bps"] - 12274.277395511901) <= 1e-6
    assert abs(sum(item["net_bps"] for item in summary.values()) - EXPECTED_NET_BPS) <= 1e-6
