"""Inference-only adapters for the exact three references.

Input is a closed-bar, freshness-validated feature frame. Feature generation
and model export parity are separate required acceptance checks.
"""
import json
import numpy as np
import pandas as pd
from live_trading.core.frozen_model import read_declared, load_frozen_model, predict_frozen, utc
from live_trading.core.entry_schedule import VERSION as ENTRY_VERSION
from live_trading.core.reference_exit import VERSION as EXIT_VERSION
from live_trading.core.reference_pause import VERSION as PAUSE_VERSION

LONG = "LONG_FROZEN_CORE_69K"
REGIMES = {"SHORT_CAUSAL_RANKER_SIDEWAYS_H96": "SIDEWAYS_LOWVOL",
           "SHORT_CAUSAL_RANKER_TRANSITION_H96": "TRANSITION"}
SHORT_FEATURES = ("return24", "range_position48", "close_location", "rvol20", "shock_ratio",
    "atr_rank_240", "compression_ratio96", "efficiency_96", "flow_delta", "flow_z48", "delta_ratio",
    "oi_pct_6", "oi_pct_24", "funding_z_48", "relative_strength_24", "peer_basket_return_24",
    "large_delta_ratio_50k", "large_sell_p95_240", "atr_pct", "z48", "range", "range20_mean")


def short_features(frame):
    frame = pd.DataFrame({name:frame[name].to_numpy(copy=False) for name in frame.columns}, index=frame.index, copy=False)
    out = frame[list(SHORT_FEATURES)].apply(pd.to_numeric, errors="coerce").copy()
    out["close_ema24_gap"] = frame["close"] / frame["ema24"] - 1
    out["ema24_ema96_gap"] = frame["ema24"] / frame["ema96"] - 1
    out["range_ratio"] = out["range"] / out["range20_mean"].replace(0, np.nan)
    return out.replace([np.inf, -np.inf], np.nan)


def long_setup(frame, symbol, recipe):
    """Explicit equations for the frozen structure/temporal/guard recipe."""
    frame = pd.DataFrame({name:frame[name].to_numpy(copy=False) for name in frame.columns}, index=frame.index, copy=False)
    choice = recipe["choices"][symbol]
    config, rule = choice["base_config"], choice["rule"]
    if (config["candle"], config["vol"], config["context"]) != ("mild_upper_failure", "expansion", "none"):
        raise ValueError("unsupported LONG recipe; no fallback")
    close, opn, ema = frame["close"], frame["open"], frame["ema24"]
    rng = (frame["high"] - frame["low"]).replace(0, np.nan)
    x = dict(range=frame["range_position48"], ret24=frame["return24"], slope=ema/ema.shift(12)-1,
        close_ema=close/ema-1, flow=frame["flow_delta"], rvol=frame["rvol20"], peer=frame["peer_basket_return_24"],
        loc=frame["close_location"], upper=(frame["high"]-pd.concat([close,opn],axis=1).max(axis=1))/rng,
        atr_rank=frame["atr_rank_240"], shock=frame["shock_ratio"], oi6=frame["oi_pct_6"],
        oi24=frame["oi_pct_24"], funding_z=frame["funding_z_48"], flow_z=frame["flow_z48"],
        relative=frame["relative_strength_24"], compression=frame["compression_ratio96"])
    result = pd.Series(True, index=frame.index)
    for feature, field in (("range","range_floor"),("ret24","ret_floor"),("slope","slope_floor"),
                           ("flow","flow_floor"),("rvol","rvol_floor"),("peer","peer_floor")):
        result &= x[feature] >= config[field]
    if config["ema_gate"]:
        result &= x["close_ema"] > 0
    result &= (x["upper"] >= .25) | (x["loc"] <= .75)
    result &= (x["atr_rank"] >= .65) | (x["shock"] >= 1.2)
    for horizon in (6,12,24,36,48,72,96,120,168):
        x["return"+str(horizon)] = close.pct_change(horizon, fill_method=None)
    x["prior_range48"] = x["range"].shift(int(rule["prior_shift"]))
    for name, value in rule.items():
        if name in {"name", "prior_shift"}:
            continue
        feature, bound = name.rsplit("_", 1)
        if feature not in x or bound not in {"min", "max"}:
            raise ValueError("unsupported LONG rule: " + name)
        result &= np.isfinite(x[feature]) & (x[feature] >= value if bound == "min" else x[feature] <= value)
    for gate in recipe["gates"]:
        if gate["scope"] not in {symbol, "ALL"}:
            continue
        if gate["mode"] not in {"and", "or"}:
            raise ValueError("invalid LONG gate mode")
        parts = []
        for condition in gate["conditions"]:
            values = x[condition["feature"].removeprefix("signal_")]
            op = condition["operator"]
            if op not in {"ge", "le"}:
                raise ValueError("invalid LONG gate operator")
            # Missing context cannot make an exclusion false and allow entry.
            result &= np.isfinite(values)
            parts.append(values >= condition["threshold"] if op == "ge" else values <= condition["threshold"])
        if not parts:
            raise ValueError("empty LONG exclusion")
        excluded = parts[0]
        for part in parts[1:]:
            excluded = excluded & part if gate["mode"] == "and" else excluded | part
        result &= ~excluded
    return result.fillna(False)


class ThreeReferenceAdapter:
    def __init__(self, bundle_root, bundle, *, decision_at):
        self.bundle = bundle
        self.candidate = bundle["candidate_id"]
        if self.candidate not in {LONG, *REGIMES}:
            raise ValueError("unsupported exact reference identity")
        params = bundle["strategy_parameters"]
        self.recipe = json.loads(read_declared(bundle_root, params["recipe_artifact"]))
        if params.get('observation_mode')=='RAW_FIXED_NOTIONAL':
            from live_trading.core.reference_contract import validate_raw_bundle
            validate_raw_bundle(bundle,recipe=self.recipe)
        self.models = {}
        if self.candidate != LONG:
            for symbol in ("BTC","ETH","SOL"):
                model, meta = load_frozen_model(bundle_root, params["model_artifacts"][symbol],
                    candidate_id=self.candidate, candidate_version=bundle["candidate_version"], symbol=symbol,
                    feature_schema_hash=params["feature_schema_hash"], decision_at=decision_at)
                if meta["model_purpose"] != "production":
                    raise ValueError("historical model cannot serve production")
                self.models[symbol] = model, meta

    def analyze_closed(self, frame, symbol, *, decision_at, source_health):
        from . import StrategyDecision
        if symbol not in {"BTC","ETH","SOL"}:
            raise ValueError("unsupported reference symbol")
        required = self.bundle["required_context"]
        if not required or any(source_health.get(x) != "fresh" for x in required):
            return StrategyDecision(reason="required_context_not_fresh", metadata={"execution_allowed":False})
        if frame.empty or not frame.index.is_unique or not frame.index.is_monotonic_increasing:
            raise ValueError("invalid closed feature frame")
        if not isinstance(frame.index, pd.DatetimeIndex) or frame.index.tz is None:
            raise ValueError("feature timestamps require timezone")
        stamps = pd.to_datetime(frame.index, utc=True)
        if len(stamps)>1 and not (stamps.to_series().diff().dropna()==pd.Timedelta(hours=1)).all():
            raise ValueError("feature history gap")
        if stamps[-1]+pd.Timedelta(hours=1) != pd.Timestamp(utc(decision_at)):
            raise ValueError("decision must match latest closed candle availability")
        if self.candidate == LONG:
            accepted = bool(long_setup(frame,symbol,self.recipe).iloc[-1])
        else:
            model, meta = self.models[symbol]
            if utc(decision_at) < utc(meta["inference_start"]):
                raise ValueError("model not available")
            accepted = bool(predict_frozen(model,meta,short_features(frame).iloc[-1:])[1][0])
            accepted &= frame["regime_id"].iloc[-1] == REGIMES[self.candidate]
        metadata = dict(shadow_only=True, execution_allowed=False, candidate_id=self.candidate,
            candidate_version=self.bundle["candidate_version"], component=self.bundle["component"],
            entry_schedule_version=ENTRY_VERSION, entry_latency_bars=4 if self.candidate==LONG else 0,
            timeframe="1h", horizon_mode="entry_inclusive", exit_bars=48 if self.candidate==LONG else 96,
            context_fresh=True, reference_exit=dict(version=EXIT_VERSION))
        if self.candidate == LONG:
            metadata["reference_pause"] = PAUSE_VERSION
            metadata["reference_exit"]["extension"] = self.recipe["extensions"].get(symbol)
        return StrategyDecision(signal=("LONG" if self.candidate==LONG else "SHORT") if accepted else None,
                                reason="frozen_reference_setup" if accepted else "setup_false", metadata=metadata)


ADAPTERS = {candidate: ThreeReferenceAdapter for candidate in (LONG,*REGIMES)}


def build_adapter(candidate_id, bundle_root, bundle, *, decision_at):
    if bundle.get("candidate_id") != candidate_id or candidate_id not in ADAPTERS:
        raise ValueError("adapter identity mismatch; legacy fallback forbidden")
    return ADAPTERS[candidate_id](bundle_root,bundle,decision_at=decision_at)


class ThreeReferenceShadowStrategy:
    """SignalEngine bridge. Unversioned legacy enriched frames cannot enter."""
    name = "three_reference_shadow"
    fail_closed_on_error = True

    def __init__(self, config):
        from pathlib import Path
        from live_trading.core.shadow_bundle import load_shadow_bundle
        self.config = config
        self.bundles, self.adapters = {}, {}
        paths = getattr(config, "reference_bundle_paths", None)
        if not isinstance(paths, list) or not paths:
            raise ValueError("exact reference bundle paths required")
        for path in paths:
            bundle = load_shadow_bundle(path, require_unfrozen=True, verify_manifest=True)
            candidate = bundle["candidate_id"]
            if candidate not in ADAPTERS or candidate in self.bundles:
                raise ValueError("duplicate or unsupported reference bundle")
            self.bundles[candidate] = Path(bundle["_source_path"]).parent, bundle

    def analyze_candidates(self, frame):
        return self.analyze_candidates_for_symbol(frame,getattr(getattr(self,"config",None),"symbol",None))

    def preload(self, *, decision_at):
        """Verify and load the complete roster before reporting readiness.

        Build into a temporary mapping: a failure in the sixth model must not
        leave a partially usable strategy. This performs no fit or inference.
        """
        if set(self.bundles) != set(ADAPTERS):
            raise ValueError('exact three frozen adapters required for preload')
        loaded = {candidate: build_adapter(candidate, root, bundle, decision_at=decision_at)
                  for candidate, (root, bundle) in sorted(self.bundles.items())}
        if sum(len(adapter.models) for adapter in loaded.values()) != 6:
            raise ValueError('six frozen SHORT models required')
        self.adapters = loaded

    def analyze_candidates_for_symbol(self, frame, symbol):
        """One adapter/model cache shared by all three peer symbols."""
        from . import normalize_binance_symbol
        contract = frame.attrs.get("three_reference_feature_contract") or {}
        if contract.get("schema_version") != "three_reference_features_v1":
            raise ValueError("reference feature contract missing; legacy fallback forbidden")
        symbol = normalize_binance_symbol(symbol).removesuffix("USDT")
        decisions = {}
        for candidate in sorted(self.bundles):
            root, bundle = self.bundles[candidate]
            expected = bundle["strategy_parameters"].get("feature_schema_hash")
            if not expected or contract.get("feature_schema_hashes", {}).get(candidate) != expected:
                raise ValueError("reference feature schema hash mismatch")
            component = bundle["component"]
            if candidate not in self.adapters:
                self.adapters[candidate] = build_adapter(candidate,root,bundle,decision_at=contract["available_at"])
            decisions[component] = self.adapters[candidate].analyze_closed(
                frame,symbol,decision_at=contract["available_at"],source_health=contract.get("source_health", {}))
            decisions[component].metadata["decision_available_at"]=contract.get("decision_available_at",contract["available_at"])
        return decisions

    def analyze(self, frame):
        decisions = list(self.analyze_candidates(frame).values())
        return next((decision for decision in decisions if decision.signal), decisions[-1])
