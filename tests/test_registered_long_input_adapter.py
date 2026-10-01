from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analysis.strategy_factory import research_governance as gov
from analysis.strategy_factory.registered_long_input_adapter import (
    prepare_registered_long_inputs,
)
from analysis.strategy_factory.registered_trial_inputs import (
    RegisteredTrialInputs,
    verify_registered_inputs,
)
from analysis.strategy_factory.three_reference_strategy_backtrader import IDS, SYMBOLS
from data.historical_schema import OUTPUT_COLUMNS


def _ohlcv(index: pd.DatetimeIndex, symbol: str) -> pd.DataFrame:
    seed = {"BTC": 5821, "ETH": 5822, "SOL": 5823}[symbol]
    rng = np.random.default_rng(seed)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0002, 0.002, len(index))))
    opn = close * 0.999
    high = np.maximum(opn, close) * 1.02
    low = np.minimum(opn, close) * 0.99
    volume = rng.uniform(500.0, 1500.0, len(index))
    quote_volume = volume * close
    delta_ratio = rng.uniform(-0.2, 0.2, len(index))
    return pd.DataFrame(
        {
            "timestamp": index.tz_localize(None),
            "open": opn,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
            "quote_volume": quote_volume,
            "num_trades": np.full(len(index), 100),
            "taker_buy_volume": volume * 0.5,
            "taker_sell_volume": volume * 0.5,
            "taker_buy_quote_volume": quote_volume * 0.5,
            "taker_sell_quote_volume": quote_volume * 0.5,
            "taker_buy_ratio": np.full(len(index), 0.5),
            "delta_volume": volume * delta_ratio,
            "delta_ratio": delta_ratio,
        },
        columns=OUTPUT_COLUMNS,
    )


def _reference(root: Path, relative: str, table: pd.DataFrame, *, input_kind: str, symbol: str | None = None):
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(path, index=False)
    reference = {
        "path": relative.replace("\\", "/"),
        "sha256": gov.file_hash(path),
        "role": "data" if input_kind == "ohlcv_1h" else "context",
        "input_kind": input_kind,
    }
    if symbol is not None:
        reference["symbol"] = symbol
    return reference


def _fixture(
    root: Path,
    *,
    history_bars: int = 400,
    scope_start_bar: int = 250,
    scope_bars: int = 100,
    naive_context: bool = True,
    ohlcv_gap_symbol: str | None = None,
    conflicting_metrics_clock: bool = False,
    misaligned_metrics_clock: bool = False,
    observed_ohlcv_availability: bool = True,
    late_ohlcv_availability: bool = False,
    context_time_metadata: bool = True,
    missing_context_availability: bool = False,
    late_context_availability: bool = False,
):
    if scope_start_bar < 0 or scope_bars <= 0 or scope_start_bar + scope_bars > history_bars:
        raise ValueError("fixture scope must fit within its history")
    index = pd.date_range("2026-01-01", periods=history_bars, freq="1h", tz="UTC")
    refs = []
    for symbol in SYMBOLS:
        asset_index = index.delete(100) if symbol == ohlcv_gap_symbol else index
        candles = _ohlcv(asset_index, symbol)
        if observed_ohlcv_availability:
            received_at = asset_index + pd.Timedelta(hours=1)
            if late_ohlcv_availability and symbol == "BTC":
                received_at = received_at.copy()
                received_at = received_at.to_series(index=candles.index).copy()
                received_at.iloc[300] += pd.Timedelta(minutes=1)
                received_at = pd.DatetimeIndex(received_at)
            candles["received_at"] = received_at
        ohlcv_ref = _reference(
            root, f"data/historical/{symbol}USDT_1h.parquet", candles,
            input_kind="ohlcv_1h", symbol=symbol,
        )
        if observed_ohlcv_availability:
            ohlcv_ref["availability_column"] = "received_at"
        refs.append(ohlcv_ref)
        flow = pd.DataFrame({
            "timestamp": index.tz_localize(None) if naive_context else index,
            "agg_trade_quote_volume": np.full(len(index), 1000.0),
            "agg_large_buy_quote_10k": np.full(len(index), 300.0),
            "agg_large_sell_quote_10k": np.full(len(index), 200.0),
            "agg_large_delta_quote_10k": np.full(len(index), 100.0),
            "agg_large_buy_quote_50k": np.full(len(index), 100.0),
            "agg_large_sell_quote_50k": np.full(len(index), 50.0),
            "agg_large_delta_quote_50k": np.full(len(index), 50.0),
        })
        flow_decisions = index + pd.Timedelta(hours=1)
        if naive_context:
            flow_decisions = flow_decisions.tz_localize(None)
        if context_time_metadata:
            if not (missing_context_availability and symbol == "BTC"):
                flow["available_at"] = flow_decisions
            flow["decision_at"] = flow_decisions
        if late_context_availability and symbol == "BTC":
            late_available_at = index[300] + pd.Timedelta(hours=1, minutes=1)
            if naive_context:
                late_available_at = late_available_at.tz_localize(None)
            flow.loc[300, "available_at"] = late_available_at
        refs.append(_reference(
            root, f"data/microstructure/{symbol}USDT_aggtrades_1h.parquet", flow,
            input_kind="flow_1h", symbol=symbol,
        ))
        metrics_clock = pd.date_range(
            index[0] - pd.Timedelta(hours=24),
            periods=len(index) * 12 + 24 * 12 + 1,
            freq="5min",
            tz="UTC",
        )
        if misaligned_metrics_clock:
            metrics_clock = metrics_clock + pd.Timedelta(minutes=1)
        metrics_time = metrics_clock.tz_localize(None) if naive_context else metrics_clock
        metrics_decisions = metrics_clock + pd.Timedelta(minutes=5)
        if naive_context:
            metrics_decisions = metrics_decisions.tz_localize(None)
        metrics_values = {
            "create_time": metrics_time,
            "timestamp": metrics_time + (pd.Timedelta(minutes=5) if conflicting_metrics_clock else pd.Timedelta(0)),
            "sum_open_interest": np.linspace(1000.0, 1100.0, len(metrics_clock)),
        }
        if context_time_metadata:
            metrics_values.update({
                "available_at": metrics_decisions,
                "decision_at": metrics_decisions,
            })
        metrics = pd.DataFrame(metrics_values)
        metrics_ref = _reference(
            root, f"data/futures_context/{symbol}USDT_metrics_5m.parquet", metrics,
            input_kind="oi_metrics_5m", symbol=symbol,
        )
        metrics_ref["timestamp_column"] = "timestamp"
        refs.append(metrics_ref)
        funding_clock = pd.date_range(
            index[0] - pd.Timedelta(hours=48),
            periods=int((index[-1] - (index[0] - pd.Timedelta(hours=48))) / pd.Timedelta(hours=8)) + 2,
            freq="8h",
            tz="UTC",
        )
        funding_time = funding_clock.tz_localize(None) if naive_context else funding_clock
        funding_values = {
            "timestamp": funding_time,
            "funding_rate": np.full(len(funding_clock), 0.0001),
        }
        if context_time_metadata:
            funding_values.update({
                "available_at": funding_time,
                "decision_at": funding_time,
            })
        funding = pd.DataFrame(funding_values)
        refs.append(_reference(
            root, f"data/futures_context/{symbol}USDT_funding.parquet", funding,
            input_kind="funding", symbol=symbol,
        ))

    project_root = Path(__file__).resolve().parents[1]
    recipes_path = project_root / "analysis/reports/bt_strategy_refs_20260907_v3_long/frozen_recipes.json"
    recipe = json.loads(recipes_path.read_text(encoding="utf-8"))[IDS[0]]
    source_payload = {
        "scope": {"scope_start": index[0].isoformat()},
        "results": [{"mechanism_research": {"choices": recipe["choices"]}}],
    }
    gates_payload = {"results": [{"gates": recipe["gates"]}]}
    for name, value, kind in (
        ("long_source.json", source_payload, "long_signal_source"),
        ("long_gates.json", gates_payload, "long_exit_gates"),
    ):
        path = root / "recipes" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        raw = json.dumps(value, sort_keys=True).encode("utf-8")
        path.write_bytes(raw)
        refs.append({
            "path": path.relative_to(root).as_posix(),
            "sha256": hashlib.sha256(raw).hexdigest(),
            "role": "context",
            "input_kind": kind,
        })

    plan = {
        "candidate_id": IDS[0],
        "scope": {
            "symbols": list(SYMBOLS),
            "timeframe": "1h",
            "start": index[scope_start_bar].isoformat(),
            "end": index[scope_start_bar + scope_bars].isoformat(),
        },
        # The canonical OHLCV helper emits legacy naive timestamps in both
        # context modes, so the UTC conversion policy is always explicit.
        "input_time_policy": {
            "naive_timezone": "UTC",
            "oi_metrics_5m_max_age_seconds": 300,
        },
        "inputs": refs,
    }
    return plan, refs, index


def test_registered_long_preparation_requires_verified_context_clocks(tmp_path, monkeypatch):
    plan, refs, index = _fixture(tmp_path)
    inputs = verify_registered_inputs(tmp_path, refs)
    from analysis.strategy_factory.regime_mechanism_search import _load_frames
    from analysis.strategy_factory.three_reference_strategy_backtrader import prepare_long

    legacy_frames = _load_frames(
        SYMBOLS,
        tmp_path / "data/historical",
        tmp_path / "data/microstructure",
        tmp_path / "data/futures_context",
        allow_derived_oi=True,
    )
    source_ref = next(ref for ref in refs if ref.get("input_kind") == "long_signal_source")
    gates_ref = next(ref for ref in refs if ref.get("input_kind") == "long_exit_gates")
    source_payload = gov._parse_json_bytes(inputs.require(source_ref).verified_bytes, "LONG source")
    gates_payload = gov._parse_json_bytes(inputs.require(gates_ref).verified_bytes, "LONG gates")
    live_recipe = {
        "choices": source_payload["results"][0]["mechanism_research"]["choices"],
        "gates": gates_payload["results"][0]["gates"],
    }
    start = pd.Timestamp(plan["scope"]["start"])
    end = pd.Timestamp(plan["scope"]["end"]) - pd.Timedelta(hours=1)
    expected_frames = prepare_long(
        legacy_frames,
        source_payload=source_payload,
        gates_payload=gates_payload,
        start=start,
        end=end,
        signal_start=None,
    )
    peer_returns = pd.DataFrame({
        symbol: frame["close"].pct_change(24)
        for symbol, frame in legacy_frames.items()
    })
    expected_peer_basket = peer_returns.median(axis=1, skipna=True)

    # If any implementation path reopens a registered input or report, it can
    # no longer succeed after this point: only the captured byte snapshots remain.
    for reference in refs:
        (tmp_path / reference["path"]).unlink()

    def reject_governance_read(*args, **kwargs):
        pytest.fail("registered LONG preparation must not use governance path reads")

    monkeypatch.setattr(gov, "read", reject_governance_read)
    prepared = prepare_registered_long_inputs(plan, inputs)

    assert prepared.point_in_time_status == "NOT_VALIDATED"
    assert all("VERIFIED" in value for value in prepared.context_point_in_time.values())
    for symbol in SYMBOLS:
        assert prepared.decision_at[symbol].index.equals(prepared.engine_frames[symbol].index)
        pd.testing.assert_series_equal(
            prepared.decision_at[symbol],
            pd.Series(
                prepared.engine_frames[symbol].index + pd.Timedelta(hours=1),
                index=prepared.decision_at[symbol].index,
                name="decision_at",
            ),
        )
        assert prepared.observed_available_at[symbol].index.equals(
            prepared.engine_frames[symbol].index
        )
        assert prepared.observed_available_at[symbol].tolist() == (
            prepared.decision_at[symbol].tolist()
        )
        assert all(
            source["available_at"].notna().all()
            for source in prepared.context_source_clocks[symbol].values()
        )
    assert len(prepared.input_hashes) == 14
    for symbol in SYMBOLS:
        frame = prepared.engine_frames[symbol]
        assert frame.index.equals(index[250:350])
        assert list(frame.columns) == [
            "open", "high", "low", "close", "volume", "setup", "oi6", "shock",
            "context_available",
        ]
        expected_frame = expected_frames[symbol].copy()
        expected_frame["context_available"] = True
        expected_frame.index = expected_frame.index.rename(frame.index.name)
        pd.testing.assert_frame_equal(frame, expected_frame)
        from live_trading.strategies.three_reference import long_setup

        runtime_mask = long_setup(legacy_frames[symbol], symbol, live_recipe).loc[start:end]
        np.testing.assert_array_equal(frame["setup"].astype(bool), runtime_mask.to_numpy())
        peer = prepared.peer_basket_returns_24[symbol].loc[start:end]
        expected_peer = expected_peer_basket.reindex(peer.index)
        np.testing.assert_allclose(peer, expected_peer, rtol=0.0, atol=1e-12, equal_nan=True)
        assert peer.notna().any() and float(peer.std()) > 0.0
        own = peer_returns[symbol].reindex(peer.index)
        expected_relative = own - expected_peer
        np.testing.assert_allclose(
            prepared.relative_strength_24[symbol].loc[start:end],
            expected_relative,
            rtol=0.0,
            atol=1e-12,
            equal_nan=True,
        )
        expected_oi6 = legacy_frames[symbol]["oi_pct_6"].replace([np.inf, -np.inf], np.nan).fillna(0.0).loc[start:end]
        expected_shock = legacy_frames[symbol]["shock_ratio"].replace([np.inf, -np.inf], np.nan).fillna(0.0).loc[start:end]
        np.testing.assert_allclose(frame["oi6"], expected_oi6, rtol=0.0, atol=1e-12)
        np.testing.assert_allclose(frame["shock"], expected_shock, rtol=0.0, atol=1e-12)
    assert any(bool(frame["setup"].any()) for frame in prepared.engine_frames.values())


def test_registered_long_context_need_not_cover_unregistered_ohlcv_history(tmp_path):
    plan, refs, index = _fixture(
        tmp_path,
        history_bars=500,
        scope_start_bar=350,
        scope_bars=100,
    )
    baseline = prepare_registered_long_inputs(
        plan,
        verify_registered_inputs(tmp_path, refs),
    )

    for reference in refs:
        if reference.get("input_kind") != "flow_1h":
            continue
        path = tmp_path / reference["path"]
        flow = pd.read_parquet(path)
        flow_times = pd.to_datetime(flow["timestamp"], utc=True)
        flow = flow.loc[flow_times >= index[10]]
        flow.to_parquet(path, index=False)
        reference["sha256"] = gov.file_hash(path)

    prepared = prepare_registered_long_inputs(
        plan,
        verify_registered_inputs(tmp_path, refs),
    )

    assert prepared.point_in_time_status == "NOT_VALIDATED"
    for symbol in SYMBOLS:
        pd.testing.assert_frame_equal(
            prepared.engine_frames[symbol],
            baseline.engine_frames[symbol],
        )
        assert prepared.engine_frames[symbol].index.equals(index[350:450])


def test_registered_long_includes_funding_event_at_exact_scope_end_boundary(tmp_path):
    plan, refs, index = _fixture(
        tmp_path,
        scope_start_bar=240,
        scope_bars=104,
    )
    assert pd.Timestamp(plan["scope"]["end"]) == index[344]
    assert pd.Timestamp(plan["scope"]["end"]).hour % 8 == 0

    prepared = prepare_registered_long_inputs(
        plan,
        verify_registered_inputs(tmp_path, refs),
    )

    for symbol in SYMBOLS:
        assert prepared.engine_frames[symbol].index.equals(index[240:344])


def test_registered_long_exposes_declared_row_level_observed_availability(tmp_path):
    plan, refs, index = _fixture(
        tmp_path,
        naive_context=False,
        observed_ohlcv_availability=True,
    )
    prepared = prepare_registered_long_inputs(
        plan,
        verify_registered_inputs(tmp_path, refs),
    )

    assert prepared.point_in_time_status == "NOT_VALIDATED"
    for symbol in SYMBOLS:
        expected = pd.Series(
            index[250:350] + pd.Timedelta(hours=1),
            index=index[250:350],
            name="available_at",
        )
        expected.index = expected.index.tz_convert("UTC")
        expected = expected.dt.tz_convert("UTC")
        pd.testing.assert_series_equal(prepared.observed_available_at[symbol], expected)


def test_registered_long_rejects_observed_availability_after_its_row_decision(tmp_path):
    plan, refs, _ = _fixture(
        tmp_path,
        naive_context=False,
        observed_ohlcv_availability=True,
        late_ohlcv_availability=True,
    )

    with pytest.raises(ValueError, match="after decision_at for its row"):
        prepare_registered_long_inputs(plan, verify_registered_inputs(tmp_path, refs))


def test_registered_long_missing_or_duplicate_input_kind_fails_closed(tmp_path):
    plan, refs, _ = _fixture(tmp_path, naive_context=False)
    inputs = verify_registered_inputs(tmp_path, refs)

    without_flow = dict(plan)
    without_flow["inputs"] = [item for item in plan["inputs"] if item.get("input_kind") != "flow_1h" or item.get("symbol") != "BTC"]
    with pytest.raises(ValueError, match="flow_1h for BTC is missing or ambiguous"):
        prepare_registered_long_inputs(without_flow, inputs)

    duplicate_flow = dict(plan)
    btc_flow = next(item for item in plan["inputs"] if item.get("input_kind") == "flow_1h" and item.get("symbol") == "BTC")
    duplicate_flow["inputs"] = [*plan["inputs"], dict(btc_flow)]
    with pytest.raises(ValueError, match="flow_1h for BTC is missing or ambiguous"):
        prepare_registered_long_inputs(duplicate_flow, inputs)


def test_registered_long_out_of_range_scope_fails_closed(tmp_path):
    plan, refs, index = _fixture(tmp_path, naive_context=False)
    inputs = verify_registered_inputs(tmp_path, refs)
    invalid = json.loads(json.dumps(plan))
    invalid["scope"]["start"] = (index[-1] + pd.Timedelta(hours=1)).isoformat()
    invalid["scope"]["end"] = (index[-1] + pd.Timedelta(hours=7)).isoformat()

    with pytest.raises(ValueError, match="does not exactly cover the registered scope"):
        prepare_registered_long_inputs(invalid, inputs)


def test_registered_long_requires_preregistered_oi_freshness_limit(tmp_path):
    plan, refs, _ = _fixture(tmp_path)
    plan["input_time_policy"]["oi_metrics_5m_max_age_seconds"] = 301

    with pytest.raises(ValueError, match="explicitly preregister the 300-second"):
        prepare_registered_long_inputs(plan, verify_registered_inputs(tmp_path, refs))


def test_registered_long_candle_gap_is_rejected_before_signal_preparation(tmp_path):
    plan, refs, _ = _fixture(tmp_path, naive_context=False, ohlcv_gap_symbol="ETH")
    inputs = verify_registered_inputs(tmp_path, refs)

    with pytest.raises(ValueError, match="continuity|timestamp continuity"):
        prepare_registered_long_inputs(plan, inputs)


def test_registered_long_missing_context_availability_fails_before_signal_preparation(tmp_path):
    plan, refs, _ = _fixture(tmp_path, missing_context_availability=True)
    inputs = verify_registered_inputs(tmp_path, refs)

    with pytest.raises(ValueError, match=r"not point-in-time eligible \(UNKNOWN\)"):
        prepare_registered_long_inputs(plan, inputs)


def test_registered_long_missing_ohlcv_availability_fails_before_signal_preparation(tmp_path):
    plan, refs, _ = _fixture(tmp_path, observed_ohlcv_availability=False)
    inputs = verify_registered_inputs(tmp_path, refs)

    with pytest.raises(ValueError, match="lacks observed source availability"):
        prepare_registered_long_inputs(plan, inputs)


def test_registered_long_unknown_ohlcv_availability_is_explicitly_diagnostic_only(tmp_path):
    plan, refs, _ = _fixture(tmp_path, observed_ohlcv_availability=False)
    plan["input_time_policy"][
        "unknown_ohlcv_availability"
    ] = "bar_close_assumed_diagnostic_only"
    prepared = prepare_registered_long_inputs(
        plan,
        verify_registered_inputs(tmp_path, refs),
    )

    assert prepared.point_in_time_status == "NOT_VALIDATED"
    for symbol in SYMBOLS:
        assert prepared.observed_available_at[symbol].isna().all()
        assert "ohlcv_1h_availability=UNKNOWN_BAR_CLOSE_ASSUMED_DIAGNOSTIC_ONLY" in (
            prepared.context_point_in_time[symbol]
        )


def test_registered_long_unknown_context_clocks_are_event_time_diagnostic_only(tmp_path):
    plan, refs, _ = _fixture(
        tmp_path,
        observed_ohlcv_availability=False,
        context_time_metadata=False,
    )
    plan["input_time_policy"][
        "unknown_ohlcv_availability"
    ] = "bar_close_assumed_diagnostic_only"
    plan["input_time_policy"][
        "unknown_context_availability"
    ] = "event_time_diagnostic_only"

    prepared = prepare_registered_long_inputs(
        plan,
        verify_registered_inputs(tmp_path, refs),
    )

    assert prepared.point_in_time_status == "NOT_VALIDATED"
    for symbol in SYMBOLS:
        status = prepared.context_point_in_time[symbol]
        assert "flow_1h=UNKNOWN" in status
        assert "oi_metrics_5m=UNKNOWN" in status
        assert "funding=UNKNOWN" in status
        assert all(
            clocks["available_at"].isna().all()
            and clocks["decision_at"].isna().all()
            for clocks in prepared.context_source_clocks[symbol].values()
        )


@pytest.mark.parametrize(
    ("scenario", "expected_error"),
    [
        ("availability_only", r"not point-in-time eligible \(NOT_CHECKED\)"),
        ("decision_only", r"not point-in-time eligible \(UNKNOWN\)"),
        ("partial", "timestamp"),
        ("late", "after decision_at for its row"),
        ("conflicting_alternate", "clock columns disagree"),
    ],
)
def test_registered_long_event_time_fallback_never_downgrades_present_clocks(
    tmp_path,
    scenario,
    expected_error,
):
    plan, refs, _ = _fixture(
        tmp_path,
        context_time_metadata=True,
        late_context_availability=scenario == "late",
        conflicting_metrics_clock=scenario == "conflicting_alternate",
    )
    plan["input_time_policy"][
        "unknown_context_availability"
    ] = "event_time_diagnostic_only"

    if scenario in {"availability_only", "decision_only", "partial"}:
        for reference in refs:
            if reference.get("input_kind") not in {
                "flow_1h", "oi_metrics_5m", "funding"
            }:
                continue
            path = tmp_path / reference["path"]
            table = pd.read_parquet(path)
            if scenario == "availability_only":
                table = table.drop(columns="decision_at")
            elif scenario == "decision_only":
                table = table.drop(columns="available_at")
            elif scenario == "partial" and reference.get("input_kind") == "flow_1h" and reference.get("symbol") == "BTC":
                table.loc[0, "available_at"] = pd.NaT
            table.to_parquet(path, index=False)
            reference["sha256"] = gov.file_hash(path)

    inputs = verify_registered_inputs(tmp_path, refs)
    with pytest.raises(ValueError, match=expected_error):
        prepare_registered_long_inputs(plan, inputs)


def test_registered_long_late_context_availability_fails_before_signal_preparation(tmp_path):
    plan, refs, _ = _fixture(tmp_path, late_context_availability=True)
    inputs = verify_registered_inputs(tmp_path, refs)

    with pytest.raises(ValueError, match="after decision_at for its row"):
        prepare_registered_long_inputs(plan, inputs)


def test_registered_long_misaligned_context_grid_fails_before_signal_preparation(tmp_path):
    plan, refs, _ = _fixture(tmp_path, naive_context=False, misaligned_metrics_clock=True)
    inputs = verify_registered_inputs(tmp_path, refs)

    with pytest.raises(ValueError, match="5s UTC-grid tolerance"):
        prepare_registered_long_inputs(plan, inputs)


def test_registered_long_normalizes_only_subsecond_funding_grid_jitter(tmp_path):
    plan, refs, _ = _fixture(tmp_path, naive_context=False)
    jitter = pd.Timedelta(milliseconds=16)
    for reference in refs:
        if reference.get("input_kind") != "funding":
            continue
        path = tmp_path / reference["path"]
        table = pd.read_parquet(path)
        for column in ("timestamp", "available_at", "decision_at"):
            if column in table.columns:
                table[column] += jitter
        table.to_parquet(path, index=False)
        reference["sha256"] = gov.file_hash(path)

    prepared = prepare_registered_long_inputs(
        plan,
        verify_registered_inputs(tmp_path, refs),
    )

    grid_ns = pd.Timedelta(hours=8).value
    for symbol in SYMBOLS:
        funding_clock = prepared.context_source_clocks[symbol]["funding"]["timestamp"]
        assert (pd.DatetimeIndex(funding_clock).asi8 % grid_ns == 0).all()


def test_registered_long_ignores_future_funding_cadence_change(tmp_path):
    plan, refs, _ = _fixture(tmp_path, naive_context=False)
    funding_refs = [ref for ref in refs if ref.get("input_kind") == "funding"]
    for reference in funding_refs:
        path = tmp_path / reference["path"]
        table = pd.read_parquet(path)
        future = table.iloc[[-1]].copy()
        for column in ("timestamp", "available_at", "decision_at"):
            if column in future.columns:
                future[column] += pd.Timedelta(hours=4)
        table = pd.concat([table, future], ignore_index=True)
        table.to_parquet(path, index=False)
        reference["sha256"] = gov.file_hash(path)

    prepared = prepare_registered_long_inputs(plan, verify_registered_inputs(tmp_path, refs))
    end = pd.Timestamp(plan["scope"]["end"]).ceil("8h")
    for symbol in SYMBOLS:
        clocks = prepared.context_source_clocks[symbol]["funding"]
        assert pd.DatetimeIndex(clocks["timestamp"]).max() < end
        assert clocks["available_at"].notna().all()
        assert clocks["decision_at"].notna().all()
    for reference in funding_refs:
        assert gov.file_hash(tmp_path / reference["path"]) == reference["sha256"]


def test_registered_long_rejects_funding_jitter_outside_normalization_tolerance(tmp_path):
    plan, refs, _ = _fixture(tmp_path, naive_context=False)
    for reference in refs:
        if reference.get("input_kind") != "funding":
            continue
        path = tmp_path / reference["path"]
        table = pd.read_parquet(path)
        for column in ("timestamp", "available_at", "decision_at"):
            if column in table.columns:
                table[column] += pd.Timedelta(seconds=3)
        table.to_parquet(path, index=False)
        reference["sha256"] = gov.file_hash(path)

    with pytest.raises(ValueError, match="exceed the 2s UTC-grid tolerance"):
        prepare_registered_long_inputs(
            plan,
            verify_registered_inputs(tmp_path, refs),
        )


def test_registered_long_ignores_funding_cadence_before_consumed_warmup(tmp_path):
    plan, refs, index = _fixture(tmp_path, naive_context=False)
    for reference in refs:
        if reference.get("input_kind") != "funding":
            continue
        path = tmp_path / reference["path"]
        table = pd.read_parquet(path)
        old = table.iloc[[0]].copy()
        for column in ("timestamp", "available_at", "decision_at"):
            if column in old.columns:
                old[column] -= pd.Timedelta(hours=4)
        table = pd.concat([old, table], ignore_index=True)
        table.to_parquet(path, index=False)
        reference["sha256"] = gov.file_hash(path)

    prepared = prepare_registered_long_inputs(plan, verify_registered_inputs(tmp_path, refs))
    for symbol in SYMBOLS:
        clocks = prepared.context_source_clocks[symbol]["funding"]
        assert pd.DatetimeIndex(clocks["timestamp"]).min() == index[0].floor("8h")
        assert len(clocks) == len(clocks["available_at"])
        assert clocks["available_at"].notna().all()
        assert clocks["decision_at"].notna().all()


def test_registered_long_normalizes_only_in_tolerance_oi_metrics_grid_jitter(tmp_path):
    plan, refs, _ = _fixture(tmp_path, naive_context=False)
    jitter = pd.Timedelta(seconds=4)
    for reference in refs:
        if reference.get("input_kind") != "oi_metrics_5m":
            continue
        path = tmp_path / reference["path"]
        table = pd.read_parquet(path)
        for column in ("create_time", "timestamp", "available_at", "decision_at"):
            if column in table.columns:
                table[column] += jitter
        canonical_availability = pd.to_datetime(table["create_time"], utc=True).round("5min") + pd.Timedelta(minutes=4)
        for column in ("available_at", "decision_at"):
            if column in table.columns:
                table[column] = canonical_availability
        table.to_parquet(path, index=False)
        reference["sha256"] = gov.file_hash(path)

    prepared = prepare_registered_long_inputs(
        plan,
        verify_registered_inputs(tmp_path, refs),
    )

    grid_ns = pd.Timedelta(minutes=5).value
    for symbol in SYMBOLS:
        metrics_clock = prepared.context_source_clocks[symbol]["oi_metrics_5m"]["timestamp"]
        assert (pd.DatetimeIndex(metrics_clock).asi8 % grid_ns == 0).all()


def test_registered_long_rejects_oi_metrics_grid_jitter_over_five_seconds(tmp_path):
    plan, refs, _ = _fixture(tmp_path, naive_context=False)
    jitter = pd.Timedelta(seconds=6)
    for reference in refs:
        if reference.get("input_kind") != "oi_metrics_5m":
            continue
        path = tmp_path / reference["path"]
        table = pd.read_parquet(path)
        for column in ("create_time", "timestamp", "available_at", "decision_at"):
            if column in table.columns:
                table[column] += jitter
        table.to_parquet(path, index=False)
        reference["sha256"] = gov.file_hash(path)

    with pytest.raises(ValueError, match="5s UTC-grid tolerance"):
        prepare_registered_long_inputs(
            plan,
            verify_registered_inputs(tmp_path, refs),
        )


def test_registered_long_rejects_pre_scope_funding_gap_in_consumed_warmup(tmp_path):
    plan, refs, index = _fixture(tmp_path)
    missing_event = index[40]  # 2026-01-02 16:00Z, before the registered scope.
    for reference in refs:
        if reference.get("input_kind") != "funding":
            continue
        path = tmp_path / reference["path"]
        table = pd.read_parquet(path)
        table = table.loc[pd.to_datetime(table["timestamp"], utc=True) != missing_event]
        table.to_parquet(path, index=False)
        reference["sha256"] = gov.file_hash(path)

    with pytest.raises(ValueError, match="incomplete continuity in consumed warm-up/training history"):
        prepare_registered_long_inputs(
            plan,
            verify_registered_inputs(tmp_path, refs),
        )


def test_registered_long_pre_scope_open_interest_gap_does_not_poison_later_scope(tmp_path):
    plan, refs, index = _fixture(tmp_path)
    reference = next(
        item for item in refs
        if item.get("input_kind") == "oi_metrics_5m" and item.get("symbol") == "BTC"
    )
    path = tmp_path / reference["path"]
    table = pd.read_parquet(path)
    metric_time = pd.to_datetime(table["timestamp"], utc=True)
    gap_start = index[40]
    table = table.loc[~((metric_time >= gap_start) & (metric_time < gap_start + pd.Timedelta(hours=1)))]
    table.to_parquet(path, index=False)
    reference["sha256"] = gov.file_hash(path)

    prepared = prepare_registered_long_inputs(
        plan,
        verify_registered_inputs(tmp_path, refs),
    )
    assert prepared.engine_frames["BTC"]["context_available"].all()


def test_registered_long_blocks_scope_decisions_with_stale_oi_context(tmp_path):
    plan, refs, index = _fixture(tmp_path)
    reference = next(
        item for item in refs
        if item.get("input_kind") == "oi_metrics_5m" and item.get("symbol") == "BTC"
    )
    path = tmp_path / reference["path"]
    table = pd.read_parquet(path)
    metric_time = pd.to_datetime(table["timestamp"], utc=True)
    gap_start = index[300]
    table = table.loc[
        ~((metric_time >= gap_start) & (metric_time < gap_start + pd.Timedelta(hours=1)))
    ]
    table.to_parquet(path, index=False)
    reference["sha256"] = gov.file_hash(path)

    prepared = prepare_registered_long_inputs(
        plan,
        verify_registered_inputs(tmp_path, refs),
    )

    assert not prepared.engine_frames["BTC"].loc[index[300], "context_available"]
    assert prepared.engine_frames["BTC"].loc[index[299], "context_available"]
    assert prepared.engine_frames["BTC"].loc[index[301], "context_available"]
    assert prepared.engine_frames["ETH"]["context_available"].all()


def test_registered_long_propagates_partial_hour_oi_gap_to_derived_features(tmp_path):
    plan, refs, index = _fixture(tmp_path)
    reference = next(
        item for item in refs
        if item.get("input_kind") == "oi_metrics_5m" and item.get("symbol") == "BTC"
    )
    path = tmp_path / reference["path"]
    table = pd.read_parquet(path)
    metric_time = pd.to_datetime(table["timestamp"], utc=True)
    missing_close_observation = index[300] + pd.Timedelta(minutes=55)
    table = table.loc[metric_time != missing_close_observation]
    table.to_parquet(path, index=False)
    reference["sha256"] = gov.file_hash(path)

    prepared = prepare_registered_long_inputs(
        plan,
        verify_registered_inputs(tmp_path, refs),
    )

    available = prepared.engine_frames["BTC"]["context_available"]
    assert not available.loc[index[300]]
    assert available.loc[index[301]]
    assert available.loc[index[305]]
    assert not available.loc[index[306]]  # oi_pct_6 needs the missing OI close.
    assert available.loc[index[307]]
    assert available.loc[index[323]]
    assert not available.loc[index[324]]  # oi_pct_24 uses the same missing denominator.
    assert available.loc[index[325]]


def test_registered_long_final_missing_oi_observation_blocks_last_row_not_preparation(tmp_path):
    plan, refs, index = _fixture(
        tmp_path, scope_start_bar=300, scope_bars=99
    )
    reference = next(
        item for item in refs
        if item.get("input_kind") == "oi_metrics_5m" and item.get("symbol") == "BTC"
    )
    path = tmp_path / reference["path"]
    table = pd.read_parquet(path)
    metric_time = pd.to_datetime(table["timestamp"], utc=True)
    final_scope_open = index[398]
    final_close_observation = final_scope_open + pd.Timedelta(minutes=55)
    table = table.loc[
        (metric_time <= final_close_observation)
        & (metric_time != final_close_observation)
    ]
    table.to_parquet(path, index=False)
    reference["sha256"] = gov.file_hash(path)

    prepared = prepare_registered_long_inputs(
        plan,
        verify_registered_inputs(tmp_path, refs),
    )

    assert prepared.engine_frames["BTC"].index.equals(index[300:399])
    assert not prepared.engine_frames["BTC"]["context_available"].iloc[-1]
    assert prepared.engine_frames["BTC"]["context_available"].iloc[:-1].all()


def test_registered_long_does_not_require_oi_or_funding_before_consumed_market_history(tmp_path):
    plan, refs, index = _fixture(tmp_path)
    consumed_end = index[350]
    funding_start = index[0].floor("8h")
    funding_end = index[349].floor("8h") + pd.Timedelta(hours=8)
    for reference in refs:
        kind = reference.get("input_kind")
        if kind not in {"oi_metrics_5m", "funding"}:
            continue
        path = tmp_path / reference["path"]
        table = pd.read_parquet(path)
        timestamp_column = "timestamp" if kind == "funding" else "timestamp"
        event_time = pd.to_datetime(table[timestamp_column], utc=True)
        if kind == "oi_metrics_5m":
            table = table.loc[(event_time >= index[0]) & (event_time < consumed_end)]
        else:
            table = table.loc[(event_time >= funding_start) & (event_time < funding_end)]
        table.to_parquet(path, index=False)
        reference["sha256"] = gov.file_hash(path)

    prepared = prepare_registered_long_inputs(
        plan,
        verify_registered_inputs(tmp_path, refs),
    )

    for symbol in SYMBOLS:
        assert prepared.engine_frames[symbol].index.equals(index[250:350])


@pytest.mark.parametrize("bad_value", ["missing-column", "malformed"])
def test_registered_long_rejects_structurally_invalid_open_interest(tmp_path, bad_value):
    plan, refs, _ = _fixture(tmp_path, naive_context=False)
    reference = next(
        item for item in refs
        if item.get("input_kind") == "oi_metrics_5m" and item.get("symbol") == "BTC"
    )
    path = tmp_path / reference["path"]
    table = pd.read_parquet(path)
    if bad_value == "missing-column":
        table = table.drop(columns=["sum_open_interest"])
    else:
        table["sum_open_interest"] = table["sum_open_interest"].map(str)
        table.loc[100, "sum_open_interest"] = "not-a-number"
    table.to_parquet(path, index=False)
    reference["sha256"] = gov.file_hash(path)
    inputs = verify_registered_inputs(tmp_path, refs)

    with pytest.raises(ValueError, match="open-interest"):
        prepare_registered_long_inputs(plan, inputs)


@pytest.mark.parametrize("bad_value", ["missing", "zero", "infinity"])
def test_registered_long_blocks_hour_when_final_oi_value_is_unusable(tmp_path, bad_value):
    plan, refs, index = _fixture(tmp_path, naive_context=False)
    reference = next(
        item for item in refs
        if item.get("input_kind") == "oi_metrics_5m" and item.get("symbol") == "BTC"
    )
    path = tmp_path / reference["path"]
    table = pd.read_parquet(path)
    target_open = index[260]
    target_close_observation = target_open + pd.Timedelta(minutes=55)
    metric_clock = pd.DatetimeIndex(pd.to_datetime(table[reference["timestamp_column"]], utc=True))
    position = int(np.flatnonzero(metric_clock == target_close_observation)[0])
    if bad_value == "missing":
        table.loc[position, "sum_open_interest"] = np.nan
    elif bad_value == "zero":
        table.loc[position, "sum_open_interest"] = 0.0
    else:
        table.loc[position, "sum_open_interest"] = np.inf
    table.to_parquet(path, index=False)
    reference["sha256"] = gov.file_hash(path)

    prepared = prepare_registered_long_inputs(plan, verify_registered_inputs(tmp_path, refs))

    assert not bool(prepared.engine_frames["BTC"].loc[target_open, "context_available"])


def test_registered_long_rejects_infinite_native_hourly_open_interest(tmp_path):
    plan, refs, index = _fixture(tmp_path, naive_context=False)
    native = pd.DataFrame({
        "timestamp": index,
        "sum_open_interest": np.full(len(index), 1200.0),
        "available_at": index,
        "decision_at": index,
    })
    native.loc[100, "sum_open_interest"] = np.inf
    refs.append(_reference(
        tmp_path,
        "data/futures_context/BTCUSDT_open_interest_1h.parquet",
        native,
        input_kind="oi_1h",
        symbol="BTC",
    ))
    plan["inputs"] = refs
    inputs = verify_registered_inputs(tmp_path, refs)

    with pytest.raises(ValueError, match="open-interest"):
        prepare_registered_long_inputs(plan, inputs)


def test_registered_long_rejects_unvalidated_alternate_context_clock(tmp_path):
    plan, refs, _ = _fixture(tmp_path, naive_context=False, conflicting_metrics_clock=True)
    inputs = verify_registered_inputs(tmp_path, refs)

    with pytest.raises(ValueError, match="clock columns disagree"):
        prepare_registered_long_inputs(plan, inputs)


def test_registered_long_utc_naive_context_requires_explicit_timezone_policy(tmp_path):
    plan, refs, _ = _fixture(tmp_path)
    inputs = verify_registered_inputs(tmp_path, refs)
    plan.pop("input_time_policy")

    with pytest.raises(ValueError, match="300-second OI metrics freshness limit|explicit naive_timezone='UTC' policy"):
        prepare_registered_long_inputs(plan, inputs)


def test_registered_long_rehashes_captured_bytes_instead_of_trusting_container(tmp_path):
    plan, refs, _ = _fixture(tmp_path, naive_context=False)
    verified = verify_registered_inputs(tmp_path, refs)
    entries = list(verified.verified_inputs)
    entries[0] = replace(entries[0], verified_bytes=entries[0].verified_bytes + b"tampered")
    forged_container = RegisteredTrialInputs(_entries=tuple(entries))

    with pytest.raises(ValueError, match="SHA-256 mismatch|captured input bytes do not match their registered hash"):
        prepare_registered_long_inputs(plan, forged_container)
