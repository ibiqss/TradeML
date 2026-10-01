from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analysis.strategy_factory import research_governance as gov
from analysis.strategy_factory import registered_long_input_adapter as market_adapter
from analysis.strategy_factory import registered_short_input_adapter as short_adapter
from analysis.strategy_factory.registered_short_input_adapter import (
    SHORT_CANDIDATE_REGIMES,
    SHORT_CANDIDATE_SEMANTICS,
    SHORT_CANDIDATE_VERSION,
    SHORT_ENGINE_CONFIG,
    prepare_registered_short_inputs,
)
from analysis.strategy_factory.registered_short_signal_generator import (
    BASE_FEATURES,
    MIN_CALIBRATION_ROWS,
    MIN_TRAIN_ROWS,
    MODEL_PARAMETERS,
    MODEL_SEED,
)
from analysis.strategy_factory.registered_trial_inputs import verify_registered_inputs
from analysis.strategy_factory.three_reference_strategy_backtrader import SYMBOLS
from data.historical_schema import OUTPUT_COLUMNS


_SOURCE_PATH = "analysis/reports/regime_mechanism_ls_730d_219d_v1_short_causal_ranker.json"
_CANDIDATES = tuple(SHORT_CANDIDATE_REGIMES)


def _ohlcv(index: pd.DatetimeIndex, symbol: str) -> pd.DataFrame:
    rng = np.random.default_rng({"BTC": 6021, "ETH": 6022, "SOL": 6023}[symbol])
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0001, 0.0015, len(index))))
    open_ = np.r_[close[0], close[:-1]]
    high = np.maximum(open_, close) * 1.015
    low = np.minimum(open_, close) * 0.985
    volume = rng.uniform(500.0, 1500.0, len(index))
    quote_volume = volume * close
    delta_ratio = rng.uniform(-0.2, 0.2, len(index))
    return pd.DataFrame(
        {
            "timestamp": index.tz_localize(None),
            "open": open_,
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


def _write_ref(root: Path, relative: str, frame: pd.DataFrame, *, kind: str, symbol: str):
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)
    return {
        "path": relative,
        "sha256": gov.file_hash(path),
        "role": "data" if kind == "ohlcv_1h" else "context",
        "input_kind": kind,
        "symbol": symbol,
    }


def _fixture(
    root: Path,
    candidate_pair: tuple[str, str] | None = None,
    *,
    history_bars: int = 400,
    scope_start_bar: int = 250,
    scope_bars: int = 100,
    history_start: str = "2025-10-01",
    context_time_metadata: bool = True,
    missing_context_availability: bool = False,
    late_context_availability: bool = False,
    misaligned_metrics_clock: bool = False,
    conflicting_metrics_clock: bool = False,
):
    candidate_id, candidate_version = candidate_pair or _CANDIDATES[0]
    regime = SHORT_CANDIDATE_REGIMES[(candidate_id, candidate_version)]
    if scope_start_bar < 0 or scope_bars <= 0 or scope_start_bar + scope_bars > history_bars:
        raise ValueError("fixture scope must be a non-empty interval within its history")
    index = pd.date_range(history_start, periods=history_bars, freq="1h", tz="UTC")
    refs = []
    for symbol in SYMBOLS:
        phase = {"BTC": 0.0, "ETH": 0.7, "SOL": 1.4}[symbol]
        flow_step = np.arange(len(index), dtype=float)
        candles = _ohlcv(index, symbol)
        candles["received_at"] = index + pd.Timedelta(hours=1)
        ohlcv_ref = _write_ref(
            root,
            f"data/historical/{symbol}USDT_1h.parquet",
            candles,
            kind="ohlcv_1h",
            symbol=symbol,
        )
        ohlcv_ref["availability_column"] = "received_at"
        refs.append(ohlcv_ref)
        flow = pd.DataFrame({
            "timestamp": index,
            "agg_trade_quote_volume": 1000.0 + 50.0 * np.cos(flow_step / 9.0 + phase),
            "agg_large_buy_quote_10k": 300.0 + 30.0 * np.sin(flow_step / 13.0 + phase),
            "agg_large_sell_quote_10k": 200.0 + 20.0 * np.cos(flow_step / 11.0 + phase),
            "agg_large_delta_quote_10k": (
                100.0
                + 30.0 * np.sin(flow_step / 13.0 + phase)
                - 20.0 * np.cos(flow_step / 11.0 + phase)
            ),
            "agg_large_buy_quote_50k": 100.0 + 12.0 * np.sin(flow_step / 17.0 + phase),
            "agg_large_sell_quote_50k": 50.0 + 10.0 * np.cos(flow_step / 19.0 + phase),
            "agg_large_delta_quote_50k": (
                50.0
                + 12.0 * np.sin(flow_step / 17.0 + phase)
                - 10.0 * np.cos(flow_step / 19.0 + phase)
            ),
        })
        flow_decisions = index + pd.Timedelta(hours=1)
        if context_time_metadata:
            if not (missing_context_availability and symbol == "BTC"):
                flow["available_at"] = flow_decisions
            flow["decision_at"] = flow_decisions
        if late_context_availability and symbol == "BTC":
            flow.loc[300, "available_at"] = index[300] + pd.Timedelta(hours=1, minutes=1)
        refs.append(_write_ref(
            root,
            f"data/microstructure/{symbol}USDT_aggtrades_1h.parquet",
            flow,
            kind="flow_1h",
            symbol=symbol,
        ))
        metrics_index = pd.date_range(
            index[0] - pd.Timedelta(hours=24),
            periods=history_bars * 12 + 24 * 12 + 1,
            freq="5min",
            tz="UTC",
        )
        if misaligned_metrics_clock:
            metrics_index = metrics_index + pd.Timedelta(minutes=1)
        metrics_decisions = metrics_index + pd.Timedelta(minutes=5)
        metrics = pd.DataFrame({
            "create_time": metrics_index,
            "sum_open_interest": np.linspace(1000.0, 1200.0, len(metrics_index)),
        })
        if conflicting_metrics_clock:
            metrics["timestamp"] = metrics_index + pd.Timedelta(minutes=5)
        if context_time_metadata:
            metrics["available_at"] = metrics_decisions
            metrics["decision_at"] = metrics_decisions
        metrics_ref = _write_ref(
            root,
            f"data/futures_context/{symbol}USDT_metrics_5m.parquet",
            metrics,
            kind="oi_metrics_5m",
            symbol=symbol,
        )
        metrics_ref["timestamp_column"] = "create_time"
        refs.append(metrics_ref)
        funding_index = pd.date_range(
            index[0] - pd.Timedelta(hours=48),
            periods=int((index[-1] - (index[0] - pd.Timedelta(hours=48))) / pd.Timedelta(hours=8)) + 2,
            freq="8h",
            tz="UTC",
        )
        funding = pd.DataFrame({
            "timestamp": funding_index,
            "funding_rate": 0.0001 + 0.00002 * np.sin(
                np.arange(len(funding_index), dtype=float) / 3.0 + phase
            ),
        })
        if context_time_metadata:
            funding["available_at"] = funding_index
            funding["decision_at"] = funding_index
        refs.append(_write_ref(
            root,
            f"data/futures_context/{symbol}USDT_funding.parquet",
            funding,
            kind="funding",
            symbol=symbol,
        ))

    quantiles = {"BTC": 0.70, "ETH": 0.80, "SOL": 0.90}
    source = {
        "schema_version": "short_70k_causal_ranker_v1",
        "report": "SHORT_70K_CAUSAL_RANKER",
        "side_scope": "SHORT_ONLY",
        "symbols": list(SYMBOLS),
        "canonical_validation": [{
            "spec": {
                "experiment_id": f"short_70k_causal_ranker_{regime}_96",
                "candidate_id": "SHORT_70K_CAUSAL_RANKER",
                "candidate_version": "short_70k_causal_ranker_v1",
                "side": "SHORT",
                "timeframe": "1h",
                "regime_id": regime,
                "symbols": list(SYMBOLS),
                "execution_profile": {"horizon_bars": 96, "entry_latency_bars": 0},
                "exit_spec": {
                    "horizon_bars": 96,
                    "stop_atr_mult": None,
                    "target_rr": None,
                },
            },
            "mechanism_research": {
                "regime": regime,
                "horizon_bars": 96,
                "selected_by_symbol": {
                    symbol: {"quantile": quantiles[symbol], "threshold": 999999.0}
                    for symbol in SYMBOLS
                },
            },
        }],
    }
    source_bytes = json.dumps(source, sort_keys=True, separators=(",", ":")).encode("utf-8")
    source_file = root / _SOURCE_PATH
    source_file.parent.mkdir(parents=True, exist_ok=True)
    source_file.write_bytes(source_bytes)
    refs.append({
        "path": _SOURCE_PATH,
        "sha256": hashlib.sha256(source_bytes).hexdigest(),
        "role": "context",
        "input_kind": "short_signal_source",
    })

    plan = {
        "seed": 20260901,
        "candidate_id": candidate_id,
        "candidate_version": candidate_version,
        "scope": {
            "symbols": list(SYMBOLS),
            "regimes": [regime],
            "timeframe": "1h",
            "start": index[scope_start_bar].isoformat(),
            "end": (
                index[scope_start_bar + scope_bars]
                if scope_start_bar + scope_bars < history_bars
                else index[-1] + pd.Timedelta(hours=1)
            ).isoformat(),
        },
        "split": {"embargo_bars": 3},
        "input_time_policy": {
            "naive_timezone": "UTC",
            "oi_metrics_5m_max_age_seconds": 300,
        },
        "inputs": refs,
    }
    return plan, refs, index, quantiles, source_bytes


def _stub_classifier(monkeypatch, pinned_regime: str):
    def classify(frame: pd.DataFrame, *, timeframe: str):
        assert timeframe == "1h"
        return pd.DataFrame({
            "efficiency_96": np.full(len(frame), 0.25),
            "atr_14": np.full(len(frame), 1.0),
            "atr_rank_240": np.full(len(frame), 0.5),
            "shock_ratio": np.full(len(frame), 1.0),
            "regime_id": pinned_regime,
        }, index=frame.index)

    monkeypatch.setattr(market_adapter, "classify_regimes", classify)


def _fold_evidence(
    symbol, regime, quantile, index, *, inference_start, inference_end,
    feature_unavailable_rows=0, fold=1,
):
    fit_cutoff = inference_start - pd.Timedelta(hours=100)
    max_available = fit_cutoff - pd.Timedelta(hours=4)
    calibration_start = fit_cutoff
    calibration_end = inference_start
    inference_rows = int((inference_end - inference_start) / pd.Timedelta(hours=1))
    return {
        "symbol": symbol,
        "regime_id": regime,
        "fold": fold,
        "training_rows": 100,
        "training_interval": {
            "start": (fit_cutoff - pd.Timedelta(hours=100)).isoformat(),
            "end_exclusive": fit_cutoff.isoformat(),
        },
        "training_max_label_available_at": max_available.isoformat(),
        "training_max_label_available_at_plus_embargo": (
            max_available + pd.Timedelta(hours=3)
        ).isoformat(),
        "fit_cutoff": fit_cutoff.isoformat(),
        "calibration_interval": {
            "start": calibration_start.isoformat(),
            "end_exclusive": calibration_end.isoformat(),
            "regime_rows": 100,
            "rows": 100,
            "feature_missing_regime_rows": 0,
        },
        "quantile": quantile,
        "threshold": 0.25,
        "calibration_threshold_tie_rows": 1,
        "inference_threshold_tie_rows": 1,
        "calibration_label_uses": "none",
        "inference_interval": {
            "start": inference_start.isoformat(),
            "end_exclusive": inference_end.isoformat(),
            "regime_rows": inference_rows,
            "feature_rows": inference_rows - feature_unavailable_rows,
            "feature_unavailable_rows": feature_unavailable_rows,
            "setup_rows": min(1, inference_rows),
        },
        "fixed_parameters": {
            "horizon_bars": 96,
            "label_available_after_bars": 97,
            "round_trip_cost_bps": 20.0,
            "train_lookback_bars": 100,
            "calibration_bars": 100,
            "inference_bars": inference_rows,
            "step_bars": inference_rows,
            "embargo_bars": 3,
            "minimum_train_rows": MIN_TRAIN_ROWS,
            "minimum_calibration_rows": MIN_CALIBRATION_ROWS,
            "model": "HistGradientBoostingRegressor",
            "model_parameters": dict(MODEL_PARAMETERS),
            "seed": MODEL_SEED,
            "feature_columns": list(BASE_FEATURES) + [
                "close_ema24_gap", "ema24_ema96_gap", "range_ratio"
            ],
            "threshold_operator": "gte",
            "threshold_tie_policy": "include_all_scores_equal_to_threshold",
        },
    }


@pytest.mark.parametrize("candidate_pair", _CANDIDATES)
def test_short_preparation_uses_captured_canonical_source_and_exact_scope(
    tmp_path,
    monkeypatch,
    candidate_pair,
):
    plan, refs, index, quantiles, source_bytes = _fixture(tmp_path, candidate_pair)
    inputs = verify_registered_inputs(tmp_path, refs)
    pinned_regime = SHORT_CANDIDATE_REGIMES[candidate_pair]
    _stub_classifier(monkeypatch, pinned_regime)
    calls = {}

    def fake_generator(frames, *, regime_id, quantiles, embargo_bars):
        calls.update(
            regime_id=regime_id,
            quantiles=dict(quantiles),
            embargo_bars=embargo_bars,
            frames=frames,
        )
        outputs = {}
        evidence = []
        for symbol, frame in frames.items():
            outputs[symbol] = frame.assign(setup=frame["regime_id"].eq(regime_id))
            evidence.append(_fold_evidence(
                symbol,
                regime_id,
                    quantiles[symbol],
                    frame.index,
                    inference_start=frame.index[250],
                    inference_end=index[350],
            ))
        return outputs, evidence

    monkeypatch.setattr(short_adapter, "generate_registered_short_signals", fake_generator)
    for reference in refs:
        (tmp_path / reference["path"]).unlink()
    monkeypatch.setattr(
        gov,
        "read",
        lambda *args, **kwargs: pytest.fail("adapter must not read ambient files"),
    )

    prepared = prepare_registered_short_inputs(plan, inputs)

    expected_index = index[250:350]
    assert calls["regime_id"] == pinned_regime
    assert calls["quantiles"] == quantiles
    assert calls["embargo_bars"] == 3
    assert all(frame.index.tz is not None and str(frame.index.tz) == "UTC" for frame in calls["frames"].values())
    assert prepared.point_in_time_status == "NOT_VALIDATED"
    assert all("VERIFIED" in value for value in prepared.context_point_in_time.values())
    for symbol in SYMBOLS:
        assert prepared.decision_at[symbol].index.equals(prepared.engine_frames[symbol].index)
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
    assert prepared.candidate_id == candidate_pair[0]
    assert prepared.candidate_version == SHORT_CANDIDATE_VERSION
    assert prepared.regime_id == pinned_regime
    assert prepared.quantiles == quantiles
    assert prepared.embargo_bars == 3
    assert prepared.input_hashes["short_signal_source"] == hashlib.sha256(source_bytes).hexdigest()
    assert prepared.registration_evidence["candidate_id"] == candidate_pair[0]
    assert prepared.registration_evidence["candidate_version"] == candidate_pair[1]
    assert prepared.registration_evidence["quantile_source"]["path"] == _SOURCE_PATH
    assert prepared.registration_evidence["quantile_source"]["sha256"] == hashlib.sha256(source_bytes).hexdigest()
    assert prepared.registration_evidence["input_hashes"] == prepared.input_hashes
    assert prepared.registration_evidence["split"]["embargo_bars"] == 3
    assert prepared.registration_evidence["candidate_semantics"] == dict(SHORT_CANDIDATE_SEMANTICS)
    assert prepared.engine_config == dict(SHORT_ENGINE_CONFIG)
    assert prepared.engine_config["side"] == "SHORT"
    assert prepared.engine_config["delay"] == 0
    assert prepared.engine_config["horizon"] == 96
    assert prepared.engine_config["exit_mode"] == "next_open"
    assert prepared.engine_config["cost_bps"] == 20.0
    assert len(prepared.rolling_evidence) == len(SYMBOLS)
    for symbol in SYMBOLS:
        frame = prepared.engine_frames[symbol]
        assert frame.index.equals(expected_index)
        assert len(frame) == 100
        assert list(frame.columns) == [
            "open", "high", "low", "close", "volume", "setup",
            "context_available", "oi6", "shock",
        ]
        assert frame["context_available"].all()
        assert pd.api.types.is_bool_dtype(frame["setup"].dtype)
        assert frame["setup"].astype(bool).all()
        assert (frame["oi6"] == 0.0).all() and (frame["shock"] == 0.0).all()
        assert prepared.peer_basket_returns_24[symbol].notna().any()
        assert prepared.relative_strength_24[symbol].notna().any()
    assert all(item["fixed_parameters"]["embargo_bars"] == 3 for item in prepared.rolling_evidence)


def test_short_allows_explicit_false_model_warmup_before_first_inference_fold():
    index = pd.date_range("2025-10-01", periods=400, freq="1h", tz="UTC")
    expected_index = index[:300]
    regime = "SIDEWAYS_LOWVOL"
    quantiles = {symbol: 0.7 for symbol in SYMBOLS}
    outputs = {
        symbol: pd.DataFrame({"setup": False}, index=index)
        for symbol in SYMBOLS
    }
    evidence = [
        _fold_evidence(
            symbol,
            regime,
            quantiles[symbol],
            index,
            inference_start=index[200],
            inference_end=index[300],
        )
        for symbol in SYMBOLS
    ]

    clipped, validated_evidence = short_adapter._validate_signal_outputs(
        outputs,
        evidence,
        expected_index=expected_index,
        regime_id=regime,
        embargo_bars=3,
        quantiles=quantiles,
    )
    assert all(not frame["setup"].any() for frame in clipped.values())
    assert len(validated_evidence) == len(SYMBOLS)


def test_short_rejects_setup_during_model_warmup():
    index = pd.date_range("2025-10-01", periods=300, freq="1h", tz="UTC")
    regime = "SIDEWAYS_LOWVOL"
    quantiles = {symbol: 0.7 for symbol in SYMBOLS}
    outputs = {
        symbol: pd.DataFrame({"setup": False}, index=index)
        for symbol in SYMBOLS
    }
    outputs[SYMBOLS[0]].loc[index[100], "setup"] = True
    evidence = [
        _fold_evidence(
            symbol,
            regime,
            quantiles[symbol],
            index,
            inference_start=index[200],
            inference_end=index[300 - 1] + pd.Timedelta(hours=1),
        )
        for symbol in SYMBOLS
    ]

    with pytest.raises(ValueError, match="emitted setup before its first fitted inference fold"):
        short_adapter._validate_signal_outputs(
            outputs,
            evidence,
            expected_index=index,
            regime_id=regime,
            embargo_bars=3,
            quantiles=quantiles,
        )


def test_short_rejects_training_history_that_starts_after_registered_scope():
    index = pd.date_range("2025-10-01", periods=300, freq="1h", tz="UTC")
    regime = "SIDEWAYS_LOWVOL"
    quantiles = {symbol: 0.7 for symbol in SYMBOLS}
    evidence = [
        _fold_evidence(
            symbol,
            regime,
            quantiles[symbol],
            index,
            inference_start=index[201],
            inference_end=index[300 - 1] + pd.Timedelta(hours=1),
        )
        for symbol in SYMBOLS
    ]

    with pytest.raises(ValueError, match="first training interval starts after registered scope"):
        short_adapter.validate_registered_short_rolling_evidence(
            evidence,
            expected_index=index,
            regime_id=regime,
            embargo_bars=3,
            quantiles=quantiles,
        )


def test_short_rejects_gap_after_warmup_even_when_final_fold_reaches_scope_end():
    index = pd.date_range("2025-10-01", periods=310, freq="1h", tz="UTC")
    regime = "SIDEWAYS_LOWVOL"
    quantiles = {symbol: 0.7 for symbol in SYMBOLS}
    evidence = []
    for symbol in SYMBOLS:
        evidence.extend((
            _fold_evidence(
                symbol,
                regime,
                quantiles[symbol],
                index,
                inference_start=index[200],
                inference_end=index[250],
                fold=1,
            ),
            _fold_evidence(
                symbol,
                regime,
                quantiles[symbol],
                index,
                inference_start=index[260],
                inference_end=index[310 - 1] + pd.Timedelta(hours=1),
                fold=2,
            ),
        ))

    with pytest.raises(ValueError, match="inference schedule has a gap/overlap"):
        short_adapter.validate_registered_short_rolling_evidence(
            evidence,
            expected_index=index,
            regime_id=regime,
            embargo_bars=3,
            quantiles=quantiles,
        )


def test_short_rejects_feature_guard_and_wrong_canonical_source_path(tmp_path, monkeypatch):
    plan, refs, _, _, _ = _fixture(tmp_path)
    inputs = verify_registered_inputs(tmp_path, refs)
    feature_guard_plan = dict(plan)
    feature_guard_plan["candidate_id"] = "SHORT_70K_SIDEWAYS_FEATURE_GUARD"
    feature_guard_plan["candidate_version"] = "short_70k_sideways_feature_guard_v1"
    with pytest.raises(ValueError, match="candidate/version identity mismatch"):
        prepare_registered_short_inputs(feature_guard_plan, inputs)

    wrong_source_plan = dict(plan)
    wrong_refs = [dict(reference) for reference in refs]
    source_ref = next(item for item in wrong_refs if item["input_kind"] == "short_signal_source")
    source_ref["path"] = "analysis/reports/other_short_ranker.json"
    wrong_source_plan["inputs"] = wrong_refs
    with pytest.raises(ValueError, match="canonical H96 source path"):
        prepare_registered_short_inputs(wrong_source_plan, inputs)


def test_short_rejects_feature_guard_input_and_unregistered_scope_or_embargo(tmp_path):
    plan, refs, index, _, _ = _fixture(tmp_path)
    inputs = verify_registered_inputs(tmp_path, refs)

    feature_guard_plan = dict(plan)
    feature_guard_plan["inputs"] = [
        *refs,
        {
            "path": "analysis/strategy_factory/blueprints/sideways_feature_guard.json",
            "sha256": "0" * 64,
            "role": "context",
            "input_kind": "short_feature_guard_blueprint",
        },
    ]
    with pytest.raises(ValueError, match="feature_guard blueprint/input"):
        prepare_registered_short_inputs(feature_guard_plan, inputs)

    invalid_scope = json.loads(json.dumps(plan))
    invalid_scope["scope"]["end"] = (index[-1] + pd.Timedelta(hours=2)).isoformat()
    with pytest.raises(ValueError, match="does not exactly cover the registered scope"):
        prepare_registered_short_inputs(invalid_scope, inputs)

    invalid_embargo = json.loads(json.dumps(plan))
    invalid_embargo["split"].pop("embargo_bars")
    with pytest.raises(ValueError, match="preregistered split.embargo_bars"):
        prepare_registered_short_inputs(invalid_embargo, inputs)


def test_short_rejects_candidate_scope_regime_mismatch(tmp_path):
    plan, refs, _, _, _ = _fixture(tmp_path)
    inputs = verify_registered_inputs(tmp_path, refs)
    plan["scope"]["regimes"] = ["TRANSITION"]

    with pytest.raises(ValueError, match="scope regime does not match"):
        prepare_registered_short_inputs(plan, inputs)


def test_short_missing_context_availability_fails_before_signal_generation(tmp_path, monkeypatch):
    plan, refs, _, _, _ = _fixture(tmp_path, missing_context_availability=True)
    inputs = verify_registered_inputs(tmp_path, refs)
    monkeypatch.setattr(
        short_adapter,
        "generate_registered_short_signals",
        lambda *_args, **_kwargs: pytest.fail("signal generation must not run"),
    )

    with pytest.raises(ValueError, match=r"not point-in-time eligible \(UNKNOWN\)"):
        prepare_registered_short_inputs(plan, inputs)


def test_short_unknown_context_is_event_time_diagnostic_only(tmp_path):
    plan, refs, _, _, _ = _fixture(tmp_path, context_time_metadata=False)
    plan["input_time_policy"][
        "unknown_context_availability"
    ] = "event_time_diagnostic_only"
    inputs = verify_registered_inputs(tmp_path, refs)

    market = market_adapter.prepare_registered_market_frames(
        plan,
        inputs,
        adapter="SHORT",
    )

    assert all("flow_1h=UNKNOWN" in value for value in market.context_point_in_time.values())
    assert all("oi_metrics_5m=UNKNOWN" in value for value in market.context_point_in_time.values())
    assert all("funding=UNKNOWN" in value for value in market.context_point_in_time.values())
    for clocks in market.context_source_clocks.values():
        assert all(
            source_clock["available_at"].isna().all()
            and source_clock["decision_at"].isna().all()
            for source_clock in clocks.values()
        )


def test_short_unknown_context_full_adapter_stays_not_validated(tmp_path, monkeypatch):
    plan, refs, index, quantiles, _ = _fixture(
        tmp_path,
        context_time_metadata=False,
    )
    plan["input_time_policy"][
        "unknown_context_availability"
    ] = "event_time_diagnostic_only"
    inputs = verify_registered_inputs(tmp_path, refs)
    regime = SHORT_CANDIDATE_REGIMES[
        (plan["candidate_id"], plan["candidate_version"])
    ]
    _stub_classifier(monkeypatch, regime)

    def fake_generator(frames, *, regime_id, quantiles, embargo_bars):
        outputs = {}
        evidence = []
        for symbol, frame in frames.items():
            outputs[symbol] = frame.assign(setup=frame["regime_id"].eq(regime_id))
            evidence.append(
                _fold_evidence(
                    symbol,
                    regime_id,
                    quantiles[symbol],
                    frame.index,
                    inference_start=frame.index[250],
                    inference_end=index[350],
                )
            )
        return outputs, evidence

    monkeypatch.setattr(
        short_adapter,
        "generate_registered_short_signals",
        fake_generator,
    )

    prepared = prepare_registered_short_inputs(plan, inputs)

    assert prepared.point_in_time_status == "NOT_VALIDATED"
    assert all("flow_1h=UNKNOWN" in value for value in prepared.context_point_in_time.values())
    assert all("oi_metrics_5m=UNKNOWN" in value for value in prepared.context_point_in_time.values())
    assert all("funding=UNKNOWN" in value for value in prepared.context_point_in_time.values())
    assert all(
        source_clock["available_at"].isna().all()
        and source_clock["decision_at"].isna().all()
        for clocks in prepared.context_source_clocks.values()
        for source_clock in clocks.values()
    )


def test_short_adapter_rejects_generator_signal_on_stale_source_context(
    tmp_path,
    monkeypatch,
):
    plan, refs, index, quantiles, _ = _fixture(tmp_path)
    reference = next(
        item for item in refs
        if item.get("input_kind") == "oi_metrics_5m" and item.get("symbol") == "BTC"
    )
    path = tmp_path / reference["path"]
    table = pd.read_parquet(path)
    metric_time = pd.to_datetime(table["create_time"], utc=True)
    gap_start = index[300]
    table = table.loc[
        ~((metric_time >= gap_start) & (metric_time < gap_start + pd.Timedelta(hours=1)))
    ]
    table.to_parquet(path, index=False)
    reference["sha256"] = gov.file_hash(path)
    inputs = verify_registered_inputs(tmp_path, refs)
    regime = SHORT_CANDIDATE_REGIMES[
        (plan["candidate_id"], plan["candidate_version"])
    ]
    _stub_classifier(monkeypatch, regime)

    def fake_generator(frames, *, regime_id, quantiles, embargo_bars):
        outputs = {}
        evidence = []
        for symbol, frame in frames.items():
            outputs[symbol] = frame.assign(setup=False)
            if symbol == "BTC":
                outputs[symbol].loc[index[300], "setup"] = True
                # Simulate a defective generator that failed to propagate the
                # adapter's unavailable source-data mask.
                outputs[symbol].loc[index[300], "context_available"] = True
            evidence.append(
                _fold_evidence(
                    symbol,
                    regime_id,
                    quantiles[symbol],
                    frame.index,
                    inference_start=index[250],
                    inference_end=index[350],
                )
            )
        return outputs, evidence

    monkeypatch.setattr(
        short_adapter,
        "generate_registered_short_signals",
        fake_generator,
    )

    with pytest.raises(ValueError, match="signal on unavailable context"):
        prepare_registered_short_inputs(plan, inputs)


def test_short_adapter_final_missing_oi_observation_blocks_last_row_not_preparation(
    tmp_path,
    monkeypatch,
):
    plan, refs, index, quantiles, _ = _fixture(
        tmp_path, scope_start_bar=300, scope_bars=100
    )
    reference = next(
        item for item in refs
        if item.get("input_kind") == "oi_metrics_5m" and item.get("symbol") == "BTC"
    )
    path = tmp_path / reference["path"]
    table = pd.read_parquet(path)
    metric_time = pd.to_datetime(table["create_time"], utc=True)
    final_close_observation = index[-1] + pd.Timedelta(minutes=55)
    table = table.loc[
        (metric_time <= final_close_observation)
        & (metric_time != final_close_observation)
    ]
    table.to_parquet(path, index=False)
    reference["sha256"] = gov.file_hash(path)
    inputs = verify_registered_inputs(tmp_path, refs)
    regime = SHORT_CANDIDATE_REGIMES[
        (plan["candidate_id"], plan["candidate_version"])
    ]
    _stub_classifier(monkeypatch, regime)
    scope_end = pd.Timestamp(plan["scope"]["end"])

    def fake_generator(frames, *, regime_id, quantiles, embargo_bars):
        outputs = {}
        evidence = []
        for symbol, frame in frames.items():
            outputs[symbol] = frame.assign(setup=False)
            evidence.append(_fold_evidence(
                symbol,
                regime_id,
                quantiles[symbol],
                frame.index,
                inference_start=index[300],
                inference_end=scope_end,
                feature_unavailable_rows=1 if symbol == "BTC" else 0,
            ))
        return outputs, evidence

    monkeypatch.setattr(short_adapter, "generate_registered_short_signals", fake_generator)
    prepared = prepare_registered_short_inputs(plan, inputs)

    assert prepared.engine_frames["BTC"].index.equals(index[300:400])
    assert not prepared.engine_frames["BTC"]["context_available"].iloc[-1]
    assert prepared.engine_frames["BTC"]["context_available"].iloc[:-1].all()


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
def test_short_event_time_fallback_never_downgrades_present_clocks(
    tmp_path,
    monkeypatch,
    scenario,
    expected_error,
):
    plan, refs, _, _, _ = _fixture(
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
            elif (
                scenario == "partial"
                and reference.get("input_kind") == "flow_1h"
                and reference.get("symbol") == "BTC"
            ):
                table.loc[0, "available_at"] = pd.NaT
            table.to_parquet(path, index=False)
            reference["sha256"] = gov.file_hash(path)

    inputs = verify_registered_inputs(tmp_path, refs)
    monkeypatch.setattr(
        short_adapter,
        "generate_registered_short_signals",
        lambda *_args, **_kwargs: pytest.fail(
            "unsafe availability-clock fallback must fail before signal generation"
        ),
    )
    with pytest.raises(ValueError, match=expected_error):
        prepare_registered_short_inputs(plan, inputs)


def test_short_late_context_availability_fails_before_signal_generation(tmp_path, monkeypatch):
    plan, refs, _, _, _ = _fixture(tmp_path, late_context_availability=True)
    inputs = verify_registered_inputs(tmp_path, refs)
    monkeypatch.setattr(
        short_adapter,
        "generate_registered_short_signals",
        lambda *_args, **_kwargs: pytest.fail("signal generation must not run"),
    )

    with pytest.raises(ValueError, match="after decision_at for its row"):
        prepare_registered_short_inputs(plan, inputs)


def test_short_misaligned_context_grid_fails_before_signal_generation(tmp_path, monkeypatch):
    plan, refs, _, _, _ = _fixture(tmp_path, misaligned_metrics_clock=True)
    inputs = verify_registered_inputs(tmp_path, refs)
    monkeypatch.setattr(
        short_adapter,
        "generate_registered_short_signals",
        lambda *_args, **_kwargs: pytest.fail("signal generation must not run"),
    )

    with pytest.raises(ValueError, match="5s UTC-grid tolerance"):
        prepare_registered_short_inputs(plan, inputs)


def test_short_legacy_naive_ohlcv_requires_explicit_utc_policy(tmp_path):
    plan, refs, _, _, _ = _fixture(tmp_path)
    inputs = verify_registered_inputs(tmp_path, refs)
    plan.pop("input_time_policy")

    with pytest.raises(ValueError, match="300-second OI metrics freshness limit|explicit naive_timezone='UTC' policy"):
        prepare_registered_short_inputs(plan, inputs)


def test_short_missing_ohlcv_availability_fails_before_signal_generation(tmp_path, monkeypatch):
    plan, refs, _, _, _ = _fixture(tmp_path)
    ohlcv_ref = next(ref for ref in refs if ref["input_kind"] == "ohlcv_1h")
    ohlcv_ref.pop("availability_column")
    inputs = verify_registered_inputs(tmp_path, refs)
    monkeypatch.setattr(
        short_adapter,
        "generate_registered_short_signals",
        lambda *_args, **_kwargs: pytest.fail("signal generation must not run"),
    )

    with pytest.raises(ValueError, match="lacks observed source availability"):
        prepare_registered_short_inputs(plan, inputs)
