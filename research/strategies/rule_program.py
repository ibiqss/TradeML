"""Bounded declarative strategies, independent of candidate/family names.

Only past/current market observations are expressions. No Python from a
proposal is imported or evaluated. Research and runtime call this interpreter;
an independent oracle is a separate acceptance requirement.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from collections.abc import Mapping

import numpy as np
import pandas as pd
from data.decision_schedule import entry_open


class _ShallowCopyDict(dict):
    """Frame metadata that pandas copies shallowly.

    pandas deep-copies ``DataFrame.attrs`` on nearly every operation; per-bar
    trace dictionaries made each feature step cost about a second. Copies keep
    their own top-level mapping (so a copy's key assignment never leaks back);
    the immutable per-bar records inside are shared.
    """

    def __deepcopy__(self, memo):
        return type(self)(self)

    def __copy__(self):
        return type(self)(self)


class _ShallowCopyList(list):
    def __deepcopy__(self, memo):
        return type(self)(self)

    def __copy__(self):
        return type(self)(self)


def _read_only(*_, **__):
    raise TypeError("frozen engine metadata is immutable; build a modified copy instead")


class _FrozenDict(dict):
    """Immutable nested engine metadata: every (deep) copy may share it.

    pandas deep-copies DataFrame.attrs on each derived frame; for per-bar
    lifecycle inputs that turned every cell read into a full tree copy.
    Immutability makes sharing safe: a tampering attempt raises instead of
    leaking into another frame, and JSON/hash bytes equal those of plain dicts.
    """
    __slots__ = ()
    __setitem__ = __delitem__ = clear = pop = popitem = setdefault = update = __ior__ = _read_only

    def __deepcopy__(self, memo):
        return self

    def __copy__(self):
        return self

    def __reduce__(self):
        return (type(self), (dict(self),))


class _FrozenList(list):
    __slots__ = ()
    __setitem__ = __delitem__ = __iadd__ = __imul__ = append = extend = insert = pop = remove = clear = sort = reverse = _read_only

    def __deepcopy__(self, memo):
        return self

    def __copy__(self):
        return self

    def __reduce__(self):
        return (type(self), (list(self),))


def freeze(value):
    """Recursively immutable copy of plain JSON-like engine metadata."""
    if isinstance(value, dict):
        return value if type(value) is _FrozenDict else _FrozenDict((key, freeze(item)) for key, item in value.items())
    if isinstance(value, list):
        return value if type(value) is _FrozenList else _FrozenList(freeze(item) for item in value)
    return value


def thaw(value):
    """Plain mutable copy (for deliberately altered test/tamper copies)."""
    if isinstance(value, dict):
        return {key: thaw(item) for key, item in value.items()}
    if isinstance(value, list):
        return [thaw(item) for item in value]
    return value

SCHEMA = "tradebotu_rule_program_v1"
CONTEXT_PROGRAM_SCHEMA = "tradebotu_rule_program_v2"
LIFECYCLE_PROGRAM_SCHEMA = "tradebotu_rule_program_v3"
PORTFOLIO_SCHEMA = "tradebotu_rule_portfolio_v1"
CONTEXT_PORTFOLIO_SCHEMA = "tradebotu_rule_portfolio_v2"
LIFECYCLE_PORTFOLIO_SCHEMA = "tradebotu_rule_portfolio_v3"
LIFECYCLE_SCHEMAS = frozenset({LIFECYCLE_PROGRAM_SCHEMA, LIFECYCLE_PORTFOLIO_SCHEMA})
PORTFOLIO_SCHEMAS = frozenset({PORTFOLIO_SCHEMA, CONTEXT_PORTFOLIO_SCHEMA, LIFECYCLE_PORTFOLIO_SCHEMA})
ADAPTER = "declarative_shared_engine_v1"
# v3 portfolios only: LONG and SHORT components hold separate same-symbol books.
HEDGED_POLICY = "registered_component_priority_hedged_sides"
# v3 only: entries are decided on 1h bars whose CLOSE is on this UTC grid.
CADENCES = frozenset({1, 2, 3, 4, 6, 8, 12, 24})
VERSION = "rule_program_economic_v6"


def adapter_version(program, released=False):
    suffix = "v8" if program.get("schema_version") in LIFECYCLE_SCHEMAS else "v7" if program.get("schema_version") in {CONTEXT_PROGRAM_SCHEMA, CONTEXT_PORTFOLIO_SCHEMA} else "v6"
    return "rule_program_" + ("release_" if released else "economic_") + suffix
PRICE_FIELDS = frozenset({"open", "high", "low", "close", "volume"})
UNARY = frozenset({"lag", "difference", "pct_change", "rolling_mean", "rolling_std",
                   "rolling_min", "rolling_max", "rolling_sum", "ema", "abs"})
BINARY = frozenset({"add", "subtract", "multiply", "divide"})
COMPARISONS = frozenset({"gt", "ge", "lt", "le", "eq", "cross_above", "cross_below"})
MAX_NODES = 256
MAX_DEPTH = 12
MAX_WINDOW = 10000


def _exact(value, fields, label):
    if not isinstance(value, dict) or set(value) != set(fields):
        raise ValueError(f"{label}: exact fields required")


def _integer(value, label, minimum=1):
    if type(value) is not int or not minimum <= value <= MAX_WINDOW:
        raise ValueError(f"{label}: bounded integer required")


def validate_program(program):
    """Validate semantics without inspecting any outcomes or market files."""
    if isinstance(program, dict) and isinstance(program.get("schema_version"), str) and program.get("schema_version") in PORTFOLIO_SCHEMAS:
        return _validate_portfolio(program)
    advanced = isinstance(program, dict) and program.get("schema_version") == LIFECYCLE_PROGRAM_SCHEMA
    contextual = isinstance(program, dict) and program.get("schema_version") in {CONTEXT_PROGRAM_SCHEMA, LIFECYCLE_PROGRAM_SCHEMA}
    _exact(program, {"schema_version", "side", "timeframe", "fields", "features", "setup",
                     "trigger", "confirmation", "invalidation", "entry", "exit"} | ({"context"} if contextual else set()) | ({"lifecycle"} if advanced else set()), "strategy program")
    if not isinstance(program["schema_version"],str) or program["schema_version"] not in {SCHEMA, CONTEXT_PROGRAM_SCHEMA, LIFECYCLE_PROGRAM_SCHEMA} or program["side"] not in ("LONG", "SHORT"):
        raise ValueError("CAPABILITY_REQUIRED: unsupported strategy schema/side")
    if program["timeframe"] != "1h":
        raise ValueError("CAPABILITY_REQUIRED: shared economic lifecycle currently consumes 1h bars")
    fields = program["fields"]
    if (not isinstance(fields, list) or any(not isinstance(k, str) or not k.isidentifier() for k in fields)
            or len(fields) != len(set(fields)) or not PRICE_FIELDS.issubset(fields)):
        raise ValueError("strategy fields require unique named raw columns including OHLCV")
    if any(any(token in k.lower() for token in ("future", "target", "outcome", "pnl", "label")) for k in fields):
        raise ValueError("outcome/target columns cannot be strategy inputs")
    if contextual:
        from research.features.market_context import validate_bindings
        if not (advanced and program["context"] == {} and set(fields) == PRICE_FIELDS):
            validate_bindings(program["context"], fields, optional_inputs=advanced)
    features = program["features"]
    if (not isinstance(features, dict) or len(features) > 64 or
            any(not isinstance(k, str) or not k.isidentifier() or k in fields for k in features)):
        raise ValueError("bounded, uniquely named feature graph required")
    count = [0]
    if advanced:
        from research.strategies import rule_primitives as extended
    node_limit, depth_limit = (4096, 32) if advanced else (MAX_NODES, MAX_DEPTH)

    def walk(node, depth=0, rule=False, stack=()):
        count[0] += 1
        if count[0] > node_limit or depth > depth_limit or not isinstance(node, dict):
            raise ValueError("bounded declarative graph required")
        if rule:
            if set(node) in ({"all"}, {"any"}):
                key = next(iter(node))
                if not isinstance(node[key], list) or not 1 <= len(node[key]) <= 16:
                    raise ValueError("nonempty bounded boolean rule required")
                for child in node[key]:
                    walk(child, depth + 1, True, stack)
            elif set(node) == {"within", "rule"}:
                _integer(node["within"], "within")
                walk(node["rule"], depth + 1, True, stack)
            else:
                _exact(node, {"left", "op", "right"}, "comparison")
                if not isinstance(node["op"], str) or node["op"] not in COMPARISONS:
                    raise ValueError("CAPABILITY_REQUIRED: unsupported comparison")
                walk(node["left"], depth + 1, stack=stack)
                walk(node["right"], depth + 1, stack=stack)
        elif set(node) == {"value"}:
            value = node["value"]
            try:
                finite = type(value) in (float, int) and math.isfinite(value)
            except OverflowError:
                finite = False
            if not finite:
                raise ValueError("finite numeric constant required")
        elif set(node) == {"field"}:
            if not isinstance(node["field"], str) or node["field"] not in fields:
                raise ValueError("CAPABILITY_REQUIRED: undeclared raw field")
        elif set(node) == {"feature"}:
            name = node["feature"]
            if not isinstance(name, str) or name not in features or name in stack:
                raise ValueError("unknown/cyclic feature reference")
            # A reused feature can be reached along a deeper path. Checking
            # only its first visit lets a valid shallow DAG hide an overdeep
            # expansion. Bound the expanded graph on every reference.
            walk(features[name], depth + 1, stack=(*stack, name))
        else:
            op = node.get("op")
            if not isinstance(op, str):
                raise ValueError("CAPABILITY_REQUIRED: feature operator must be named")
            if advanced and extended.handles(node):
                extended.validate_node(node, lambda child: walk(child, depth + 1, stack=stack))
            elif op in BINARY:
                _exact(node, {"op", "left", "right"}, "binary feature")
                walk(node["left"], depth + 1, stack=stack)
                walk(node["right"], depth + 1, stack=stack)
            elif op in UNARY:
                _exact(node, {"op", "arg"} if op == "abs" else {"op", "arg", "bars"}, "past feature")
                if op != "abs":
                    _integer(node["bars"], op, 0 if op == "lag" else 1)
                walk(node["arg"], depth + 1, stack=stack)
            else:
                raise ValueError(f"CAPABILITY_REQUIRED: unknown feature operator {op!r}")

    for name in features:
        walk({"feature": name})
    for name in ("setup", "trigger", "confirmation", "invalidation"):
        walk(program[name], rule=True)
    cadence = advanced and "decision_cadence_hours" in program["entry"]
    _exact(program["entry"], {"latency_bars", "max_receipt_delay_seconds"} | ({"decision_cadence_hours"} if cadence else set()), "entry policy")
    if cadence and (type(program["entry"]["decision_cadence_hours"]) is not int or program["entry"]["decision_cadence_hours"] not in CADENCES):
        raise ValueError("decision cadence must be one of " + str(sorted(CADENCES)) + " hours")
    _integer(program["entry"]["latency_bars"], "entry latency", 0)
    delay = program["entry"]["max_receipt_delay_seconds"]
    if type(delay) not in (int, float) or not math.isfinite(delay) or not 0 <= delay < 3600:
        raise ValueError("entry requires bounded nonnegative observed receipt delay")
    _exact(program["exit"], {"horizon_bars", "mode"}, "exit policy")
    _integer(program["exit"]["horizon_bars"], "exit horizon")
    if program["exit"]["mode"] not in ("open", "close"):
        raise ValueError("CAPABILITY_REQUIRED: unsupported exit mode")
    if advanced:
        from research.strategies.rule_lifecycle_contract import validate_lifecycle
        validate_lifecycle(program["lifecycle"], base_horizon=program["exit"]["horizon_bars"],
            visit_expression=lambda node: walk(node), visit_rule=lambda node: walk(node, rule=True))


def _validate_portfolio(program):
    advanced = program["schema_version"] == LIFECYCLE_PORTFOLIO_SCHEMA
    contextual = program["schema_version"] in {CONTEXT_PORTFOLIO_SCHEMA, LIFECYCLE_PORTFOLIO_SCHEMA}
    _exact(program, {"schema_version", "side", "timeframe", "fields", "entry", "exit",
        "components", "component_priority", "conflict_policy"} | ({"context"} if contextual else set()) | ({"lifecycle"} if advanced else set()), "rule portfolio")
    hedged = program["conflict_policy"] == HEDGED_POLICY
    if program["side"] != "MIXED" or program["conflict_policy"] not in {"registered_component_priority_one_net_position", HEDGED_POLICY}:
        raise ValueError("portfolio requires explicit mixed direction and deterministic netting policy")
    if hedged and not (advanced and program["context"] == {}):
        # Hedged books re-key frames by side; context joins are bound to their symbol.
        raise ValueError("CAPABILITY_REQUIRED: hedged sides need a context-free v3 portfolio")
    components = program["components"]
    priority = program["component_priority"]
    if not isinstance(components, list) or not 1 <= len(components) <= 24:
        raise ValueError("bounded nonempty component roster required")
    ids, identities = [], set()
    for component in components:
        _exact(component, {"component_id", "candidate_id", "candidate_version", "symbols", "program", "program_hash"}, "portfolio component")
        for key in ("component_id", "candidate_id", "candidate_version"):
            if not isinstance(component[key], str) or not component[key].strip() or component[key] != component[key].strip():
                raise ValueError("component requires explicit immutable identities")
        if advanced and (component["component_id"] == "__strategy__" or len(component["component_id"]) > 256):
            raise ValueError("v3 component ID conflicts with reserved single-strategy ownership")
        if component["component_id"] in ids or (component["candidate_id"], component["candidate_version"]) in identities:
            raise ValueError("duplicate component/candidate version")
        ids.append(component["component_id"])
        identities.add((component["candidate_id"], component["candidate_version"]))
        symbols = component["symbols"]
        if not isinstance(symbols, list) or not symbols or any(not isinstance(s, str) or not s.isalnum() or s != s.upper() for s in symbols) or len(set(symbols)) != len(symbols):
            raise ValueError("component requires unique canonical symbols")
        child = component["program"]
        expected_schema = LIFECYCLE_PROGRAM_SCHEMA if advanced else CONTEXT_PROGRAM_SCHEMA if contextual else SCHEMA
        if not isinstance(child, dict) or child.get("schema_version") != expected_schema:
            raise ValueError("CAPABILITY_REQUIRED: components must be bounded raw-rule programs, not nested portfolios")
        validate_program(child)
        from analysis.pipeline_contracts import canonical_hash
        if component["program_hash"] != canonical_hash(child):
            raise ValueError("component executable hash mismatch")
        shared = ("timeframe", "fields") + (() if advanced else ("entry", "exit")) + (("context",) if contextual else ())
        # v3 components may decide on their own cadence grid; latency/receipt stay shared.
        clock = {k: v for k, v in child["entry"].items() if k != "decision_cadence_hours"} if advanced else child["entry"]
        if any(child[key] != program[key] for key in shared) or clock != program["entry"] or child["exit"]["mode"] != program["exit"]["mode"]:
            raise ValueError("CAPABILITY_REQUIRED: portfolio components must explicitly share the registered clock/exit contract")
    if advanced and program["exit"]["horizon_bars"] != max(c["program"]["exit"]["horizon_bars"] for c in components):
        # v3 components may hold for their own horizons; the portfolio declares the longest.
        raise ValueError("v3 portfolio exit horizon must equal the longest component horizon")
    if not isinstance(priority, list) or any(not isinstance(v,str) for v in priority) or len(priority) != len(ids) or set(priority) != set(ids):
        raise ValueError("component priority must contain every component exactly once")
    if advanced:
        from research.strategies.rule_lifecycle_contract import validate_lifecycle, portfolio_loss_policy
        def no_portfolio_expression(node):
            raise ValueError("checkpoint expressions belong to individual components")
        validate_lifecycle(program["lifecycle"], base_horizon=program["exit"]["horizon_bars"], visit_expression=no_portfolio_expression)
        from research.strategies.rule_lifecycle_contract import COMPONENT_ONLY, is_v2
        if is_v2(program["lifecycle"]) and any(program["lifecycle"][key] is not None for key in COMPONENT_ONLY):
            raise ValueError("signal exits, continuation, position risk and risk budgets belong to component programs")
        groups = {}
        for c in components:
            link = c["program"]["lifecycle"].get("link_group") if is_v2(c["program"]["lifecycle"]) else None
            if link is not None:
                if len(c["symbols"]) != 1:
                    raise ValueError("a linked leg trades exactly one symbol")
                groups.setdefault(link["group"], []).append(c["symbols"][0])
        if any(len(legs) < 2 or len(set(legs)) != len(legs) for legs in groups.values()):
            raise ValueError("a linked group needs two or more legs on distinct symbols")
        if groups and (hedged or any(is_v2(c["program"]["lifecycle"]) and c["program"]["lifecycle"]["scale_out"] for c in components)):
            raise ValueError("CAPABILITY_REQUIRED: linked legs cannot be combined with hedged or scale-out books")
        if any(is_v2(c["program"]["lifecycle"]) and c["program"]["lifecycle"]["exposure_limit"] is not None for c in components):
            raise ValueError("the net exposure limit is a wallet policy of the portfolio, not of a component")
        if program["lifecycle"]["checkpoint_extension"] is not None:
            raise ValueError("portfolio checkpoint belongs to its actual component owner")
        if program["lifecycle"]["loss_pause"] != portfolio_loss_policy(components):
            raise ValueError("portfolio closed-loss policy differs from component contracts")


def portfolio_components(program, symbol=None):
    """Ordered definitions, never names used as rule dispatch."""
    by_id = {c["component_id"]: c for c in program["components"]}
    return [by_id[key] for key in program["component_priority"]
        if symbol is None or symbol in by_id[key]["symbols"]]


def component_records(decision, stamp):
    if decision.components is None: return []
    chosen = decision.selected_component.loc[stamp]
    return [dict(component_id=key, side=value["definition"]["program"]["side"],
        candidate_id=value["definition"]["candidate_id"], candidate_version=value["definition"]["candidate_version"],
        program_hash=value["definition"]["program_hash"], source_setup=bool(value["decision"].setup.loc[stamp]),
        eligible=bool(value["decision"].eligible.loc[stamp]), reason=str(value["decision"].reason.loc[stamp]),
        selected=key == chosen, suppression="portfolio_required_data_unavailable" if value["decision"].setup.loc[stamp] and not decision.eligible.loc[stamp] else
        "component_priority_conflict" if value["decision"].setup.loc[stamp] and key != chosen else None)
        for key, value in decision.components.items()]


def signal_policy(component):
    return dict(component_id=component["component_id"], component_candidate_id=component["candidate_id"],
        component_candidate_version=component["candidate_version"], component_program_hash=component["program_hash"],
        side=component["program"]["side"])


def history_requirement(program):
    """Past bars needed before a decision; None means an anchored full prefix.

    EMA has infinite memory. A truncated live window must never silently
    reseed it. Nested finite windows add their history requirements.
    """
    validate_program(program)
    if program["schema_version"] in PORTFOLIO_SCHEMAS:
        requirements = [history_requirement(c["program"]) for c in portfolio_components(program)]
        return None if None in requirements else max(requirements)
    def maximum(values):
        values = list(values)
        return None if None in values else max(values, default=0)
    def walk(node):
        if "feature" in node: return walk(program["features"][node["feature"]])
        if "field" in node or "value" in node: return 0
        if "all" in node or "any" in node:
            return maximum(walk(v) for v in node.get("all", node.get("any")))
        if "within" in node:
            prior = walk(node["rule"])
            return None if prior is None else prior + node["within"] - 1
        op = node["op"]
        if program["schema_version"] == LIFECYCLE_PROGRAM_SCHEMA:
            from research.strategies import rule_primitives as extended
            if extended.handles(node): return extended.history_requirement(node, walk)
        if op == "ema": return None
        if "arg" in node:
            prior = walk(node["arg"])
            extra = 0 if op == "abs" else node["bars"] if op in {"lag", "difference", "pct_change"} else node["bars"] - 1
        else:
            prior = maximum((walk(node["left"]), walk(node["right"])))
            extra = int(op in {"cross_above", "cross_below"})
        return None if prior is None else prior + extra
    nodes = [program[k] for k in ("setup", "trigger", "confirmation", "invalidation")]
    if program["schema_version"] == LIFECYCLE_PROGRAM_SCHEMA:
        nodes += list(program["lifecycle"]["checkpoint_features"].values())
        if (program["lifecycle"].get("signal_exit") or None) is not None:
            nodes.append(program["lifecycle"]["signal_exit"]["condition"])
        if (program["lifecycle"].get("position_risk") or None) is not None:
            nodes.append(program["lifecycle"]["position_risk"]["volatility"])
    return maximum(walk(node) for node in nodes)


@dataclass(frozen=True)
class ProgramDecisions:
    setup: pd.Series
    eligible: pd.Series
    decision_at: pd.Series
    entry_at: pd.Series
    reason: pd.Series
    components: dict | None = None
    selected_component: pd.Series | None = None
    checkpoint_inputs: dict | None = None
    # v2 lifecycle only: {"signal_exit": envelopes|None, "continuation": envelopes|None}
    # (portfolios: one such mapping per component id).
    lifecycle_signals: dict | None = None


def evaluate_program(program, frame, *, observed_available_at=None, symbol=None):
    """Full mask with missing/stale blocks; same function in research/runtime.

    A late receipt delays the decision. The deterministic execution policy
    uses the first hourly open not before that decision plus declared latency;
    it never fills retroactively at the already missed open.
    """
    validate_program(program)
    if program["schema_version"] in PORTFOLIO_SCHEMAS:
        components = portfolio_components(program, symbol)
        if symbol is None or not components:
            raise ValueError("portfolio inference requires a registered component symbol")
        evaluated = {c["component_id"]: {"definition": c, "decision": evaluate_program(c["program"], frame,
            observed_available_at=observed_available_at,
            symbol=symbol if program["schema_version"] in LIFECYCLE_SCHEMAS else None)} for c in components}
        values = [v["decision"] for v in evaluated.values()]
        eligible = pd.concat([v.eligible for v in values], axis=1).all(axis=1)
        # A scalar None initializes an object Series with float NaN. Every
        # no-selection row must retain a JSON null, not an undeclared component
        # or a non-finite float (also consumed by runtime's `is not None`).
        chosen = pd.Series([None] * len(values[0].setup), index=values[0].setup.index, dtype=object)
        for key, value in evaluated.items():
            chosen.loc[chosen.isna() & eligible & value["decision"].setup] = key
        setup = chosen.notna()
        reason = pd.Series("component_setups_false", index=chosen.index)
        reason.loc[~eligible] = "portfolio_required_data_unavailable"
        reason.loc[setup] = "registered_component_selected"
        checkpoints = {key: child["decision"].checkpoint_inputs for key,child in evaluated.items()} if program["schema_version"] in LIFECYCLE_SCHEMAS else None
        signals = {key: child["decision"].lifecycle_signals for key,child in evaluated.items()} if program["schema_version"] in LIFECYCLE_SCHEMAS else None
        return ProgramDecisions(setup, eligible, values[0].decision_at, values[0].entry_at, reason, evaluated, chosen, checkpoints, signals)
    if (not isinstance(frame, pd.DataFrame) or frame.empty or not isinstance(frame.index, pd.DatetimeIndex)
            or frame.index.tz is None or not frame.index.is_unique or not frame.index.is_monotonic_increasing):
        raise ValueError("ordered unique UTC-aware raw candles required")
    metadata = frame.attrs
    # Construct the numeric working copy without pandas deep-copying provider
    # envelopes first. The immutable trace is read separately below.
    frame = pd.DataFrame(frame, copy=True)
    # Provider envelopes belong to the frame/trace, not to every arithmetic
    # Series. pandas propagates attrs to Series and compares them on concat.
    # Nested DataFrames also make that comparison ambiguous.
    frame.attrs = {}
    frame.index = frame.index.tz_convert("UTC")
    if len(frame) > 1 and not (frame.index.to_series().diff().dropna() == pd.Timedelta(hours=1)).all():
        raise ValueError("NON_COMPARABLE: missing/off-grid raw bars")
    if (frame.index.as_unit("ns").asi8 % 3_600_000_000_000 != 0).any():  # whole-hour epoch nanoseconds, any index unit
        raise ValueError("hourly raw bars must align with UTC grid")
    if not set(program["fields"]).issubset(frame.columns):
        raise ValueError("CAPABILITY_REQUIRED: required market field missing")
    for key in program["fields"]:
        if not pd.api.types.is_numeric_dtype(frame[key]) or pd.api.types.is_bool_dtype(frame[key]):
            raise ValueError("raw market fields must be numeric")
    prices = frame[["open", "high", "low", "close"]]
    if (not np.isfinite(prices.to_numpy()).all() or (prices <= 0).any().any()
            or (frame.high < prices.max(axis=1)).any() or (frame.low > prices.min(axis=1)).any()
            or (~np.isfinite(frame.volume) | frame.volume.lt(0)).any()):
        raise ValueError("invalid raw OHLCV envelope")
    index = frame.index
    cache = {}
    advanced = program["schema_version"] == LIFECYCLE_PROGRAM_SCHEMA
    if advanced:
        from research.strategies.rule_expression_graph import ExpressionGraph
        graph = ExpressionGraph(program["features"], frame, program["fields"])

    def expression(node):
        if advanced: return graph.evaluate(node)
        if "value" in node:
            return pd.Series(float(node["value"]), index=index)
        if "field" in node:
            return frame[node["field"]].astype(float).replace([np.inf, -np.inf], np.nan)
        if "feature" in node:
            name = node["feature"]
            if name not in cache:
                cache[name] = expression(program["features"][name])
            return cache[name]
        op = node["op"]
        if op in BINARY:
            left, right = expression(node["left"]), expression(node["right"])
            result = {"add": left.add, "subtract": left.sub, "multiply": left.mul,
                      "divide": left.div}[op](right.mask(right.eq(0)) if op == "divide" else right)
        else:
            arg = expression(node["arg"])
            n = node.get("bars")
            if op == "lag": result = arg.shift(n)
            elif op == "difference": result = arg.diff(n)
            elif op == "pct_change": result = arg.div(arg.shift(n).mask(arg.shift(n).eq(0))).sub(1)
            elif op == "ema":
                # A missing observation must not be silently skipped by ewm.
                result = arg.ewm(span=n, adjust=False, min_periods=n).mean().where(
                    arg.rolling(n, min_periods=n).count().eq(n))
            elif op == "abs": result = arg.abs()
            else:
                window = arg.rolling(n, min_periods=n)
                method = op.removeprefix("rolling_")
                result = getattr(window, method)()
        return result.replace([np.inf, -np.inf], np.nan)

    def rule(node):
        if "all" in node or "any" in node:
            key = "all" if "all" in node else "any"
            parts = [rule(child) for child in node[key]]
            known = pd.concat([p[1] for p in parts], axis=1).all(axis=1)
            values = pd.concat([p[0] for p in parts], axis=1)
            return (values.all(axis=1) if key == "all" else values.any(axis=1)) & known, known
        if "within" in node:
            value, known = rule(node["rule"])
            n = node["within"]
            known = known.rolling(n, min_periods=n).min().eq(1)
            return value.rolling(n, min_periods=n).max().eq(1) & known, known
        left, right = expression(node["left"]), expression(node["right"])
        known = left.notna() & right.notna()
        op = node["op"]
        if op in {"cross_above", "cross_below"}:
            known &= known.shift(1, fill_value=False)
            value = (left.gt(right) & left.shift(1).le(right.shift(1))) if op == "cross_above" else (left.lt(right) & left.shift(1).ge(right.shift(1)))
        else:
            value = getattr(left, op)(right)
        return value & known, known

    rules = [rule(program[k]) for k in ("setup", "trigger", "confirmation", "invalidation")]
    eligible = pd.concat([r[1] for r in rules], axis=1).all(axis=1)
    if program.get("context"):
        from analysis.pipeline_contracts import canonical_hash
        binding = metadata.get("context_binding")
        if (binding is None or canonical_hash(binding) != canonical_hash(program["context"])
                or not metadata.get("market_context") or symbol is not None and metadata.get("context_symbol") != symbol):
            raise ValueError("context values require the exact point-in-time join binding, not prefilled columns")
        required = [key for key,value in program["context"].items() if not advanced or value["required_for_decision"]]
        eligible &= frame[required].notna().all(axis=1)
    closes = pd.Series(index + pd.Timedelta(hours=1), index=index)
    observed = closes
    if observed_available_at is not None:
        if not isinstance(observed_available_at, pd.Series) or not isinstance(observed_available_at.index, pd.DatetimeIndex) or observed_available_at.index.tz is None:
            raise ValueError("observed receipt clock must use timezone-aware bar keys")
        observed_available_at = observed_available_at.copy()
        observed_available_at.index = observed_available_at.index.tz_convert("UTC")
        if not observed_available_at.index.equals(index):
            raise ValueError("observed receipt clock must align with every raw bar")
        if any(pd.isna(v) or pd.Timestamp(v).tzinfo is None for v in observed_available_at):
            raise ValueError("observed receipts require explicit timezone-aware times")
        observed = pd.to_datetime(observed_available_at, utc=True)
        if (observed < closes).any():
            raise ValueError("observed receipt precedes closed candle")
        # Any earlier observation used by a rolling feature must already be
        # available. An out-of-order backfill cannot leak into earlier rows.
        observed = observed.cummax()
        eligible &= observed.le(closes + pd.Timedelta(seconds=program["entry"]["max_receipt_delay_seconds"]))
    if program.get("context") and metadata.get("context_clock") != [v.isoformat() for v in observed]:
        raise ValueError("context was joined against a different decision clock")
    decision_at = observed
    entry_at = _entry_times(index, decision_at, program["entry"]["latency_bars"])
    setup = rules[0][0] & rules[1][0] & rules[2][0] & ~rules[3][0] & eligible
    cadence = program["entry"].get("decision_cadence_hours", 1)
    on_grid = pd.Series(((index + pd.Timedelta(hours=1)).hour % cadence) == 0, index=index)
    off_grid_setup = setup & ~on_grid
    setup &= on_grid
    reason = pd.Series("setup_false", index=index)
    reason.loc[rules[0][0] & ~rules[1][0]] = "trigger_false"
    reason.loc[rules[0][0] & rules[1][0] & ~rules[2][0]] = "confirmation_false"
    reason.loc[rules[3][0]] = "invalidated"
    reason.loc[~eligible] = "required_data_missing_or_stale"
    reason.loc[off_grid_setup] = "outside_decision_cadence"
    reason.loc[setup] = "declarative_setup"
    checkpoints = signals = None
    if advanced:
        from research.strategies.rule_lifecycle_contract import checkpoint_inputs, is_v2, numeric_inputs, signal_inputs
        checkpoints = checkpoint_inputs(program["lifecycle"], index=index, decision_clock=decision_at, eligible=eligible,
            expressions={key: expression(node) for key,node in program["lifecycle"]["checkpoint_features"].items()})
        if is_v2(program["lifecycle"]):
            signals = dict(signal_exit=None, continuation=None, volatility=None)
            risk = program["lifecycle"]["position_risk"]
            if risk is not None:
                signals["volatility"] = numeric_inputs(index=index, decision_clock=decision_at, eligible=eligible,
                                                       values=expression(risk["volatility"]))
            exit_rule = program["lifecycle"]["signal_exit"]
            if exit_rule is not None:
                value, known = rule(exit_rule["condition"])
                signals["signal_exit"] = signal_inputs(index=index, decision_clock=decision_at, eligible=eligible,
                                                       values=value.astype(bool), known=known.astype(bool))
            if program["lifecycle"]["continuation"] is not None:
                # "Signal still present" is the program's own final entry decision.
                signals["continuation"] = signal_inputs(index=index, decision_clock=decision_at, eligible=eligible,
                    values=setup.astype(bool), known=pd.Series(True, index=index))
    return ProgramDecisions(setup.astype(bool), eligible.astype(bool), decision_at, entry_at, reason,
                            checkpoint_inputs=checkpoints, lifecycle_signals=signals)


def _entry_times(index, decision_at, latency_bars):
    """``data.decision_schedule.entry_open`` for every bar, vectorized.

    entry_open = next whole UTC hour at/after the receipt, plus latency. Any
    input the scalar function would treat specially (unaligned open, sub-
    microsecond or early receipt, missing tz, bad latency) takes the exact
    per-bar path, so values and errors are those of entry_open itself.
    """
    def exact():
        return pd.Series(pd.to_datetime([entry_open(stamp.isoformat(), decision_at.loc[stamp].isoformat(), latency_bars)
                                         for stamp in index], utc=True), index=index)
    if type(latency_bars) is not int or not 0 <= latency_bars <= 10000 or not len(index):
        return exact()
    opened, observed = pd.DatetimeIndex(index), pd.DatetimeIndex(decision_at.loc[index])
    if opened.tz is None or observed.tz is None or observed.hasnans:
        return exact()
    hour = 3_600_000_000_000
    opens = opened.tz_convert("UTC").as_unit("ns").asi8
    receipts = observed.tz_convert("UTC").as_unit("ns").asi8
    if (opens % hour).any() or (receipts % 1000).any() or (receipts < opens + hour).any():
        return exact()
    return pd.Series(pd.to_datetime(-(-receipts // hour) * hour + latency_bars * hour, utc=True), index=index)


def execution_frames(program, frames, *, observed_clocks=None):
    """Compile only raw signals into the existing engine, never a trade list."""
    output, decisions = {}, {}
    if not isinstance(frames, Mapping) or not frames:
        raise ValueError("raw symbol frames required")
    if observed_clocks is not None and set(observed_clocks) != set(frames):
        raise ValueError("receipt clocks must cover exactly the registered symbols")
    for symbol, frame in frames.items():
        metadata = frame.attrs
        frame = pd.DataFrame(frame, copy=True)
        frame.attrs = metadata
        if isinstance(frame.index, pd.DatetimeIndex) and frame.index.tz is not None:
            frame.index = frame.index.tz_convert("UTC")
        clock = None if observed_clocks is None else observed_clocks[symbol]
        decision = evaluate_program(program, frame, observed_available_at=clock, symbol=symbol)
        decisions[symbol] = decision
        # Strip provider attrs BEFORE selecting columns, not after a costly
        # pandas __finalize__/deepcopy of the complete context source roster.
        value = pd.DataFrame(frame, copy=True)[["open", "high", "low", "close", "volume"]]
        # Existing engine executes a setup at the following open plus latency.
        # Shift late decisions once, with explicit collision suppression below.
        signal = pd.Series(False, index=frame.index)
        origins = {}
        scheduling = {}
        for stamp in frame.index[decision.setup]:
            owner = decision.entry_at.loc[stamp] - pd.Timedelta(hours=1 + program["entry"]["latency_bars"])
            if owner not in signal.index:
                scheduling[stamp.isoformat()] = "outside_execution_scope"
            elif owner in origins:
                scheduling[stamp.isoformat()] = "scheduled_bar_collision"
            else:
                origins[owner] = stamp
                signal.loc[owner] = True
                scheduling[stamp.isoformat()] = "scheduled"
        value["setup"] = signal
        # Eligibility is bound to the original candle, not the shifted owner.
        value["context_available"] = True
        value["oi6"], value["shock"] = 0., 0.
        value.attrs["signal_origins"] = _ShallowCopyDict({k.isoformat(): v.isoformat() for k, v in origins.items()})
        value.attrs["signal_scheduling"] = _ShallowCopyDict(scheduling)
        if decision.components is not None:
            value.attrs["signal_policies"] = _ShallowCopyDict({owner.isoformat(): signal_policy(decision.components[decision.selected_component.loc[origin]]["definition"])
                for owner, origin in origins.items()})
            from analysis.pipeline_contracts import canonical_hash
            value.attrs["portfolio_program_hash"] = canonical_hash(program)
        if program["schema_version"] in LIFECYCLE_SCHEMAS:
            from research.strategies.rule_lifecycle_contract import engine_inputs
            # Immutable, so pandas' per-operation attrs copies share it (see _FrozenDict).
            value.attrs["rule_lifecycle_inputs"] = freeze(engine_inputs(program, decision, index=value.index))
        output[symbol] = value
    return output, decisions
