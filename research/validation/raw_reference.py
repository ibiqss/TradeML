"""Registered raw-reference preparation; no production feature/signal builders."""
from __future__ import annotations
from analysis.strategy_factory.registered_long_input_adapter import (
    _find_ref, _load_context, _registered_market_scope,
    _validate_context_availability_for_hourly_decisions,
    _validate_oi_metric_value_availability, _validate_oi_observations,
)


def rebuild_registered_reference_frames(plan, captured_inputs, *, adapter="SHORT", raw_module=None):
    if raw_module is None:
        from analysis.strategy_factory import registered_short_raw_reference as raw_module
    SHORT_RAW_SYMBOLS = raw_module.SYMBOLS
    ShortRawReferenceTables = raw_module.ShortRawReferenceTables
    prepare_registered_short_raw_reference = raw_module.prepare_registered_short_raw_reference
    market_scope = _registered_market_scope(plan, captured_inputs, adapter=adapter)
    # Build the oracle's complete-history frames exclusively from the exact
    # hash-verified raw inputs captured above.  The production market-frame
    # and generator-frame builders are intentionally not used on this path.
    import pandas as pd

    raw_tables: dict[str, ShortRawReferenceTables] = {}
    verified_oi_context_available: dict[str, pd.Series] = {}
    for symbol in SHORT_RAW_SYMBOLS:
        ohlcv_ref = _find_ref(
            market_scope.refs, input_kind="ohlcv_1h", symbol=symbol, adapter=adapter
        )
        flow_ref = _find_ref(
            market_scope.refs, input_kind="flow_1h", symbol=symbol, adapter=adapter
        )
        metrics_ref = _find_ref(
            market_scope.refs, input_kind="oi_metrics_5m", symbol=symbol, adapter=adapter
        )
        native_ref = _find_ref(
            market_scope.refs,
            input_kind="oi_1h",
            symbol=symbol,
            required=False,
            adapter=adapter,
        )
        funding_ref = _find_ref(
            market_scope.refs, input_kind="funding", symbol=symbol, adapter=adapter
        )
        if any(
            reference is None
            for reference in (ohlcv_ref, flow_ref, metrics_ref, funding_ref)
        ):
            raise ValueError(
                f"CAPABILITY_REQUIRED: independent raw {symbol} raw table references are incomplete"
            )

        ohlcv = captured_inputs.load_ohlcv(
            ohlcv_ref,
            timeframe="1h",
            naive_timezone=market_scope.naive_timezone,
            expected_symbol=symbol,
            observed_available_at_column=ohlcv_ref.get("availability_column"),
        )
        observed_available = ohlcv.attrs.get("observed_available_at")
        if observed_available is None:
            raise ValueError(
                f"CAPABILITY_REQUIRED: independent raw {symbol} OHLCV lacks observed availability"
            )
        if "timestamp" in ohlcv.columns:
            ohlcv = ohlcv.set_index("timestamp")
        ohlcv.index = pd.DatetimeIndex(pd.to_datetime(ohlcv.index, utc=True))
        if (
            not ohlcv.index.is_unique
            or not ohlcv.index.is_monotonic_increasing
            or len(observed_available) != len(ohlcv.index)
        ):
            raise ValueError(f"independent raw {symbol} OHLCV clock/availability is malformed")
        available_clock = pd.DatetimeIndex(pd.to_datetime(observed_available, utc=True))
        if available_clock.hasnans or (
            available_clock > ohlcv.index + pd.Timedelta(hours=1)
        ).any():
            raise ValueError(
                f"independent raw {symbol} OHLCV availability is missing or after candle close"
            )

        flow, _, flow_clocks = _load_context(
            captured_inputs,
            flow_ref,
            input_kind="flow_1h",
            symbol=symbol,
            naive_timezone=market_scope.naive_timezone,
            scope_start=market_scope.scope_start,
            scope_end=market_scope.scope_end,
            unknown_context_availability=market_scope.unknown_context_availability,
            adapter=adapter,
        )
        flow_index = pd.DatetimeIndex(flow["timestamp"])
        context_start = max(ohlcv.index[0], flow_index[0])
        context_end = min(ohlcv.index[-1], flow_index[-1], market_scope.expected_scope[-1])
        context_clock = pd.date_range(context_start, context_end, freq="1h")
        if (
            context_end < market_scope.expected_scope[-1]
            or not ohlcv.index[(ohlcv.index >= context_start) & (ohlcv.index <= context_end)].equals(context_clock)
            or not flow_index[(flow_index >= context_start) & (flow_index <= context_end)].equals(context_clock)
            or not market_scope.expected_scope.isin(context_clock).all()
        ):
            raise ValueError("independent raw raw history does not provide a complete shared context clock")
        ohlcv = ohlcv.loc[context_clock].copy()
        flow = flow.loc[(flow_index >= context_start) & (flow_index <= context_end)].copy()
        metrics, _, metrics_clocks = _load_context(
            captured_inputs,
            metrics_ref,
            input_kind="oi_metrics_5m",
            symbol=symbol,
            naive_timezone=market_scope.naive_timezone,
            scope_start=market_scope.scope_start,
            scope_end=market_scope.scope_end,
            unknown_context_availability=market_scope.unknown_context_availability,
            adapter=adapter,
        )
        _validate_oi_observations(
            metrics, symbol=symbol, input_kind="oi_metrics_5m", adapter=adapter
        )
        funding, _, funding_clocks = _load_context(
            captured_inputs,
            funding_ref,
            input_kind="funding",
            symbol=symbol,
            naive_timezone=market_scope.naive_timezone,
            scope_start=market_scope.scope_start,
            scope_end=market_scope.scope_end,
            consumed_start=context_clock[0],
            unknown_context_availability=market_scope.unknown_context_availability,
            adapter=adapter,
        )
        for input_kind, source_clocks in (
            ("flow_1h", flow_clocks),
            ("oi_metrics_5m", metrics_clocks),
            ("funding", funding_clocks),
        ):
            if source_clocks["available_at"].isna().any():
                raise ValueError("CAPABILITY_REQUIRED: independent raw context lacks observed availability")
            context_available = _validate_context_availability_for_hourly_decisions(
                input_kind, source_clocks, ohlcv.index
            )
            if input_kind == "oi_metrics_5m":
                context_available &= _validate_oi_metric_value_availability(
                    metrics, source_clocks, ohlcv.index
                )
                verified_oi_context_available[symbol] = context_available
        funding_delta = pd.Timedelta("8h")
        if (
            pd.Timestamp(funding["timestamp"].iloc[0]) > ohlcv.index[0]
            or pd.Timestamp(funding["timestamp"].iloc[-1]) + funding_delta
            <= ohlcv.index[-1]
        ):
            raise ValueError(
                f"independent raw {symbol} funding does not bracket the hourly source clock"
            )

        native_oi = None
        if native_ref is not None:
            native_oi, _, native_clocks = _load_context(
                captured_inputs,
                native_ref,
                input_kind="oi_1h",
                symbol=symbol,
                naive_timezone=market_scope.naive_timezone,
                scope_start=market_scope.scope_start,
                scope_end=market_scope.scope_end,
                unknown_context_availability=market_scope.unknown_context_availability,
                adapter=adapter,
            )
            _validate_context_availability_for_hourly_decisions(
                "oi_1h", native_clocks, ohlcv.index
            )
            _validate_oi_observations(
                native_oi,
                symbol=symbol,
                input_kind="oi_1h",
                allow_missing=True,
                adapter=adapter,
            )

        raw_tables[symbol] = ShortRawReferenceTables(
            ohlcv=ohlcv,
            flow=flow,
            oi_metrics_5m=metrics,
            funding=funding,
            native_oi=native_oi,
        )

    independent_frames = prepare_registered_short_raw_reference(raw_tables)
    for symbol, frame in independent_frames.items():
        source_available = verified_oi_context_available[symbol].reindex(frame.index).fillna(False)
        features_ready = frame[["open_interest", "oi_pct_6", "oi_pct_24"]].notna().all(axis=1)
        expected_context_available = (source_available & features_ready).astype(bool)
        if not frame["context_available"].equals(expected_context_available):
            raise ValueError(
                f"independent raw {symbol} OI context availability differs from verified source clocks"
            )
    common_start = max(frame.index[0] for frame in independent_frames.values())
    generator_index = pd.date_range(
        common_start,
        market_scope.scope_end,
        freq="1h",
        inclusive="left",
    )
    if generator_index.empty or not market_scope.expected_scope.isin(generator_index).all():
        raise ValueError(
            "independent raw raw history does not cover the exact registered scope"
        )
    generator_frames: dict[str, pd.DataFrame] = {}
    for symbol in SHORT_RAW_SYMBOLS:
        source_frame = independent_frames[symbol]
        if not source_frame.index.is_unique or not source_frame.index.is_monotonic_increasing:
            raise ValueError(f"independent raw {symbol} raw clock is duplicate or unordered")
        selected_frame = source_frame.reindex(generator_index).copy()
        if selected_frame["close"].isna().any():
            raise ValueError(f"independent raw {symbol} raw history has an hourly gap")
        generator_frames[symbol] = selected_frame

    return market_scope, generator_frames
