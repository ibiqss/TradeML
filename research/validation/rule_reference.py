"""Independent scalar/numpy rule interpreter; never calls production features.

Every row uses only values at/before that row. This is a second signal
implementation, not a replay of the pandas interpreter or accepted trades.
"""
import math
from bisect import insort
import numpy as np
import pandas as pd


def reference_masks(program, frame, *, extra_rule=None):
    """Setup/eligibility masks; with ``extra_rule`` also that rule's truth/known."""
    if program.get("schema_version") in {"tradebotu_rule_portfolio_v1", "tradebotu_rule_portfolio_v2", "tradebotu_rule_portfolio_v3"}:
        raise ValueError("portfolio oracle requires explicit symbol")
    n = len(frame)
    cache = {}
    advanced = program.get("schema_version") == "tradebotu_rule_program_v3"
    if advanced:
        from research.validation.rule_expression_reference import ReferenceExpressions
        graph = ReferenceExpressions(program["features"], frame)

    def expression(node):
        if advanced: return graph.evaluate(node)
        if "value" in node:
            return np.full(n, float(node["value"]))
        if "field" in node:
            a = frame[node["field"]].to_numpy(dtype=float).copy()
            a[~np.isfinite(a)] = np.nan
            return a
        if "feature" in node:
            name = node["feature"]
            if name not in cache:
                cache[name] = expression(program["features"][name])
            return cache[name]
        op = node["op"]
        out = np.full(n, np.nan)
        if op in ("add", "subtract", "multiply", "divide"):
            a, b = expression(node["left"]), expression(node["right"])
            for i in range(n):
                if math.isfinite(a[i]) and math.isfinite(b[i]):
                    if op == "add": out[i] = a[i] + b[i]
                    elif op == "subtract": out[i] = a[i] - b[i]
                    elif op == "multiply": out[i] = a[i] * b[i]
                    elif b[i] != 0: out[i] = a[i] / b[i]
        else:
            a, k = expression(node["arg"]), node.get("bars", 1)
            state, weight, count = np.nan, 1., 0
            for i in range(n):
                if op == "ema":
                    alpha = 2. / (k + 1)
                    if math.isfinite(state):
                        weight *= 1 - alpha
                        if math.isfinite(a[i]):
                            state = (weight * state + alpha * a[i]) / (weight + alpha)
                            weight = 1.
                    elif math.isfinite(a[i]):
                        state = a[i]
                    if math.isfinite(a[i]): count += 1
                    if count >= k and i + 1 >= k and np.isfinite(a[i + 1 - k:i + 1]).all(): out[i] = state
                elif op == "abs": out[i] = abs(a[i])
                elif op == "lag":
                    if i >= k: out[i] = a[i-k]
                elif op in ("difference", "pct_change"):
                    if i >= k and math.isfinite(a[i]) and math.isfinite(a[i-k]):
                        if op == "difference": out[i] = a[i] - a[i-k]
                        elif a[i-k] != 0: out[i] = a[i] / a[i-k] - 1
                elif i + 1 >= k:
                    window = a[i + 1-k:i+1]
                    if np.isfinite(window).all():
                        if op == "rolling_mean": out[i] = math.fsum(window) / k
                        elif op == "rolling_sum": out[i] = math.fsum(window)
                        elif op == "rolling_min": out[i] = min(window)
                        elif op == "rolling_max": out[i] = max(window)
                        elif op == "rolling_std" and k > 1: out[i] = np.std(window, ddof=1)
        out[~np.isfinite(out)] = np.nan
        return out

    def rule(node):
        truth, known = np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
        if "all" in node or "any" in node:
            key = "all" if "all" in node else "any"
            parts = [rule(child) for child in node[key]]
            for i in range(n):
                known[i] = all(part[1][i] for part in parts)
                truth[i] = known[i] and (all(part[0][i] for part in parts) if key == "all" else any(part[0][i] for part in parts))
        elif "within" in node:
            value, valid = rule(node["rule"])
            k = node["within"]
            for i in range(k-1, n):
                known[i] = all(valid[i+1-k:i+1])
                truth[i] = known[i] and any(value[i+1-k:i+1])
        else:
            a, b, op = expression(node["left"]), expression(node["right"]), node["op"]
            for i in range(n):
                known[i] = math.isfinite(a[i]) and math.isfinite(b[i])
                if op in ("cross_above", "cross_below"):
                    known[i] = known[i] and i > 0 and math.isfinite(a[i-1]) and math.isfinite(b[i-1])
                if known[i]:
                    if op == "gt": truth[i] = a[i] > b[i]
                    elif op == "ge": truth[i] = a[i] >= b[i]
                    elif op == "lt": truth[i] = a[i] < b[i]
                    elif op == "le": truth[i] = a[i] <= b[i]
                    elif op == "eq": truth[i] = a[i] == b[i]
                    elif op == "cross_above": truth[i] = a[i] > b[i] and a[i-1] <= b[i-1]
                    elif op == "cross_below": truth[i] = a[i] < b[i] and a[i-1] >= b[i-1]
        return truth, known

    parts = [rule(program[key]) for key in ("setup", "trigger", "confirmation", "invalidation")]
    eligible = np.array([all(part[1][i] for part in parts) for i in range(n)])
    if program.get("context"):
        required = [key for key,value in program["context"].items() if not advanced or value["required_for_decision"]]
        eligible &= np.isfinite(frame[required].to_numpy(dtype=float)).all(axis=1)
    setup = parts[0][0] & parts[1][0] & parts[2][0] & ~parts[3][0] & eligible
    cadence = program["entry"].get("decision_cadence_hours", 1)
    if cadence != 1:
        # Independent clock arithmetic: the bar closes one hour after it opens.
        setup = setup & np.array([(stamp.hour + 1) % 24 % cadence == 0 for stamp in frame.index])
    masks = pd.Series(setup, index=frame.index), pd.Series(eligible, index=frame.index)
    if extra_rule is None:
        return masks
    truth, known = rule(extra_rule)
    return masks + (pd.Series(truth, index=frame.index), pd.Series(known, index=frame.index))


def reference_lifecycle_signals(program, frame, receipts):
    """Independent closed exit/continuation envelopes for a v2 lifecycle.

    Exit value: the exit rule, when the bar was eligible and the rule known.
    Continuation value: the program's own final entry signal. Availability is
    the cumulative receipt clock; a late receipt makes the value unknown.
    """
    lifecycle = program["lifecycle"]
    exit_rule, continuation = lifecycle.get("signal_exit"), lifecycle.get("continuation")
    risk = lifecycle.get("position_risk")
    if exit_rule is not None:
        setup, eligible, truth, known = reference_masks(program, frame, extra_rule=exit_rule["condition"])
    else:
        (setup, eligible), truth, known = reference_masks(program, frame), None, None
    volatility = None
    if risk is not None:
        from research.validation.rule_expression_reference import ReferenceExpressions
        volatility = ReferenceExpressions(program["features"], frame).evaluate(risk["volatility"])
    exits, continues, volatilities, previous = {}, {}, {}, None
    for opened in frame.index:
        receipt = pd.Timestamp(receipts.loc[opened])
        previous = receipt if previous is None else max(previous, receipt)
        ready = bool(eligible.loc[opened]) and previous <= opened+pd.Timedelta(hours=1,seconds=program["entry"]["max_receipt_delay_seconds"])
        if exit_rule is not None:
            exits[opened.isoformat()] = dict(value=bool(truth.loc[opened]) if ready and bool(known.loc[opened]) else None,
                                             available_at=previous.isoformat())
        if continuation is not None:
            continues[opened.isoformat()] = dict(value=bool(setup.loc[opened]) if ready else None, available_at=previous.isoformat())
        if volatility is not None:
            value = float(volatility[frame.index.get_loc(opened)])
            volatilities[opened.isoformat()] = dict(value=value if ready and math.isfinite(value) else None,
                                                    available_at=previous.isoformat())
    return dict(signal_exit=exits if exit_rule is not None else None,
                continuation=continues if continuation is not None else None,
                volatility=volatilities if risk is not None else None)


def reference_components(program, frame, symbol):
    """Separate composition/priority implementation, not production dispatch."""
    result = {}
    for identifier in program["component_priority"]:
        definition = next(c for c in program["components"] if c["component_id"] == identifier)
        if symbol not in definition["symbols"]: continue
        signal, eligible = reference_masks(definition["program"], frame)
        result[identifier] = (definition, signal, eligible)
    if not result: raise ValueError("portfolio oracle symbol outside component scope")
    known = pd.Series(True, index=frame.index)
    signal = pd.Series(False, index=frame.index)
    for _, child_signal, child_known in result.values():
        known &= child_known
        signal |= child_signal
    return signal & known, known, result


def reference_checkpoints(program, frame, receipts):
    """Independent whole-bar checkpoint values and availability envelopes."""
    from research.validation.rule_expression_reference import ReferenceExpressions
    graph = ReferenceExpressions(program["features"], frame)
    _, eligible = reference_masks(program, frame)
    features = {name: graph.evaluate(node) for name,node in program["lifecycle"]["checkpoint_features"].items()}
    output, previous = {}, None
    for i, opened in enumerate(frame.index):
        receipt = pd.Timestamp(receipts.loc[opened])
        previous = receipt if previous is None else max(previous, receipt)
        ready = bool(eligible.loc[opened]) and previous <= opened+pd.Timedelta(hours=1,seconds=program["entry"]["max_receipt_delay_seconds"])
        output[opened.isoformat()] = {name:dict(value=float(values[i]) if ready and math.isfinite(values[i]) else None,
                                               available_at=previous.isoformat()) for name,values in features.items()}
    return output


def reference_context_join(bindings, symbol, frame, clock, sources):
    """Separate sorted-index selection oracle; never calls production join.

Provider envelope validation may be shared, but observation choice, freshness,
values and blocked decisions are recomputed independently.
"""
    from research.features.market_context import SOURCES, utc, validate_source, source_key
    from research.features import price_regime
    from research.validation.regime_reference import reference_regimes
    out = frame.copy()
    when = pd.Series([utc(v) for v in clock], index=clock.index).cummax()
    trace = {t.isoformat(): {} for t in frame.index}
    derived = {}
    for alias, binding in bindings.items():
        key = source_key(binding, symbol)
        source = validate_source(sources[key])
        kind, column = binding["input_kind"], binding["column"]
        if kind == price_regime.KIND:
            if key not in derived:
                derived[key] = reference_regimes(source)
            source = price_regime.envelope(source, derived[key], column)
        rows = list(source.itertuples(index=False))
        # Integer receipt clocks, converted once; selection logic is unchanged.
        received_ns = pd.DatetimeIndex(source["available_at"]).tz_convert("UTC").asi8 if rows else []
        arrivals = sorted(enumerate(rows), key=lambda v: (received_ns[v[0]], v[0]))
        seen, cursor, values = [], 0, []
        cadence = SOURCES[key[0]][1]
        for opened, decision in when.items():
            while cursor < len(arrivals) and received_ns[arrivals[cursor][0]] <= decision.value:
                insort(seen, arrivals[cursor][0])
                cursor += 1
            record = dict(status="MISSING_OR_NOT_YET_AVAILABLE", source_symbol=key[1], input_kind=kind, column=column)
            value = np.nan
            if seen:
                i, row = seen[-1], rows[seen[-1]]
                observation, received = utc(row.observed_at), utc(row.available_at)
                valid = not isinstance(row.value, (bool, np.bool_)) and isinstance(row.value, (int, float, np.number)) and math.isfinite(row.value)
                if valid and kind == price_regime.KIND:
                    valid = row.value in ({-1,0,1} if column == "direction_code" else {0,1} if column == "volatility_code" else set(range(6)))
                elif valid and key[0] != "premium_index_1h" and key[2] not in {"funding_rate", "agg_delta_volume", "agg_delta_quote_volume", "agg_large_delta_quote_10k", "agg_large_delta_quote_50k"}:
                    if key[2].startswith("book_imbalance_"): valid = -1 <= row.value <= 1
                    elif key[2] in {"agg_delta_ratio","delta_ratio"}: valid = -1 <= row.value <= 1
                    elif key[2] == "agg_buyer_maker_trade_ratio": valid = 0 <= row.value <= 1
                    elif key[2] in {"open", "high", "low", "close", "mark_price", "open_interest", "notional", "sum_open_interest", "sum_open_interest_value"} or key[0] == "metrics_5m": valid = row.value > 0
                    else: valid = row.value >= 0
                gap = cadence is not None and (observation.value % (cadence * 10**9) != 0 or
                    i > 0 and observation - utc(rows[i-1].observed_at) != pd.Timedelta(seconds=cadence))
                status = "STALE" if (decision-observation).total_seconds() > binding["max_age_seconds"] else "SOURCE_GAP" if gap else (
                    "INVALID_VALUE" if not valid else "UNPROVEN_RECEIPT" if binding["availability"] == "observed" and not row.proven else "AVAILABLE")
                record.update(status=status, observed_at=observation.isoformat(), available_at=received.isoformat(), source_hash=row.source_hash, proven=bool(row.proven))
                if status == "AVAILABLE": value = float(row.value)
            values.append(value)
            trace[opened.isoformat()][alias] = record
        out[alias] = values
    out.attrs.update(market_context=trace, context_binding=bindings, context_symbol=symbol, context_clock=[v.isoformat() for v in when])
    return out
