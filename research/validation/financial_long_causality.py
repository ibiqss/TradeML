"""One-row-at-a-time raw LONG oracle: numerical non-anticipation, not PIT proof.

Only the frozen recipe's declared capabilities are implemented. No production
features/signals or accepted trade times are inputs. All 3 assets advance on
one clock; an hourly value is computed before the iterator can yield tomorrow.
Unknown historical receipts still prevent scientific causality acceptance.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.strategy_factory import research_governance as gov
from analysis.strategy_factory import registered_trial_runner as runner
from analysis.strategy_factory.registered_control_frames import deserialize_engine_frames
from research.execution.registered_inputs import verify_registered_inputs
from research.execution.long_inputs import _find_ref, _json_payload
from research.validation.financial_long_independent import rebuild

SOURCE_PATH = "research/validation/financial_long_causality.py"
METHOD = "raw_single_row_stream_all_long_masks_v1"


def _indexed(table, candidates=("timestamp", "create_time")):
    value = table.copy()
    for name in candidates:
        if name in value:
            value.index = pd.DatetimeIndex(value.pop(name))
            break
    if value.index.tz is None or not value.index.is_unique or not value.index.is_monotonic_increasing:
        raise ValueError("stream oracle requires canonical UTC source order")
    return value


def _positive(value):
    return float(value) if math.isfinite(float(value)) and value > 0 else float("nan")


def stream_frames(tables, source, gates):
    if set(tables) != {"BTC", "ETH", "SOL"}:
        raise ValueError("stream requires exact-three assets")
    choices = source["results"][0]["mechanism_research"]["choices"]
    exclusions = gates["results"][0]["gates"]
    start = pd.Timestamp(source["scope"]["scope_start"])
    data, state, output = {}, {}, {}
    for symbol, table in tables.items():
        hourly, flow = _indexed(table.ohlcv), _indexed(table.flow)
        if not hourly.index.equals(flow.index):
            raise ValueError("stream OHLCV/flow clock mismatch")
        metrics = _indexed(table.oi_metrics_5m)
        metric_col = "sum_open_interest" if "sum_open_interest" in metrics else "open_interest"
        native = _indexed(table.native_oi) if table.native_oi is not None else None
        data[symbol] = dict(hourly=hourly, rows=iter(hourly.join(flow, rsuffix="_flow").to_dict("records")),
            metrics=metrics[metric_col], metric_i=-1, native=native)
        state[symbol] = dict(close=[], high=[], low=[], volume=[], tr=[], atr_pct=[], ema=[], oi=[], ranges=[])
        output[symbol] = []
        config = choices[symbol]["base_config"]
        if (config["candle"], config["vol"], config["context"]) != ("mild_upper_failure", "expansion", "none"):
            raise ValueError("CAPABILITY_REQUIRED: streaming recipe variant")
        allowed = {"name", "prior_shift", "return48_max", "return72_max", "return96_max", "prior_range48_max",
                   "oi6_min", "oi6_max", "oi24_min", "oi24_max"} | {
            f"return{n}_{bound}" for n in (24, 36, 120, 168) for bound in ("min", "max")}
        if set(choices[symbol]["rule"]) - allowed:
            raise ValueError("CAPABILITY_REQUIRED: streaming rule bounds")
    clock = data["BTC"]["hourly"].index
    if any(not item["hourly"].index.equals(clock) for item in data.values()):
        raise ValueError("stream requires a synchronized clock")
    for i, stamp in enumerate(clock):
        fields, raw_rows, contexts = {}, {}, {}
        for symbol, item in data.items():
            row = next(item["rows"])
            raw_rows[symbol] = row
            s = state[symbol]
            c, o, h, l, v = (float(row[key]) for key in ("close", "open", "high", "low", "volume"))
            previous = s["close"][-1] if s["close"] else c
            previous_atr = np.mean(s["tr"][-14:]) if len(s["tr"]) >= 14 else float("nan")
            prior_range = ((c-min(s["low"][-48:])) / (max(s["high"][-48:])-min(s["low"][-48:]))) if i >= 48 and max(s["high"][-48:]) > min(s["low"][-48:]) else float("nan")
            s["ranges"].append(float(np.clip(prior_range, 0, 1)))
            s["tr"].append(max(h-l, abs(h-previous), abs(l-previous)))
            for key, value in (("close", c), ("high", h), ("low", l), ("volume", v)):
                s[key].append(value)
            atr = np.mean(s["tr"][-14:]) if i >= 13 else float("nan")
            s["atr_pct"].append(atr/c)
            # Average-tie percentile of current trailing ATR observation.
            window = np.asarray(s["atr_pct"][-240:])
            window = window[np.isfinite(window)]
            rank = ((sum(window < atr/c) + (sum(window == atr/c)+1)/2) / len(window)) if len(window) >= 120 else float("nan")
            ema = c if not s["ema"] else (2/25)*c + (23/25)*s["ema"][-1]
            s["ema"].append(ema)
            metric = item["metrics"]
            at = stamp + pd.Timedelta(hours=1)
            while item["metric_i"]+1 < len(metric) and metric.index[item["metric_i"]+1] < at:
                item["metric_i"] += 1
            j = item["metric_i"]
            fresh = j >= 0 and at-metric.index[j] <= pd.Timedelta(minutes=5) and math.isfinite(_positive(metric.iloc[j]))
            value = _positive(metric.iloc[j]) if fresh and metric.index[j] == stamp+pd.Timedelta(minutes=55) else float("nan")
            if item["native"] is not None:
                native = item["native"]
                name = "open_interest" if "open_interest" in native else "sum_open_interest"
                supplied = _positive(native.loc[stamp, name])
                if math.isfinite(supplied):
                    value = supplied
            s["oi"].append(value)
            returns = {f"return{n}": c/s["close"][-n-1]-1 if i >= n else float("nan") for n in (6, 12, 24, 36, 48, 72, 96, 120, 168)}
            oi = {f"oi{n}": value/s["oi"][-n-1]-1 if i >= n and math.isfinite(s["oi"][-n-1]) else float("nan") for n in (6, 24)}
            contexts[symbol] = fresh and all(math.isfinite(x) for x in (value, oi["oi6"], oi["oi24"]))
            denom = float(row["agg_trade_quote_volume"])
            flow = float(row["agg_large_delta_quote_10k"])/denom if denom else float("nan")
            if not math.isfinite(flow):
                flow = float(row["delta_ratio"])
            shift = choices[symbol]["rule"].get("prior_shift", 3)
            fields[symbol] = dict(**returns, **oi, range=s["ranges"][-1], ret24=returns["return24"],
                prior_range48=s["ranges"][-shift-1] if i >= shift else float("nan"),
                close_ema=c/ema-1 if i >= 23 else float("nan"),
                slope=ema/s["ema"][-13]-1 if i >= 35 else float("nan"), flow=flow,
                rvol=v/np.mean(s["volume"][-20:]) if i >= 4 and np.mean(s["volume"][-20:]) else 0.,
                loc=(c-l)/(h-l) if h > l else .5, upper=(h-max(o,c))/(h-l) if h > l else float("nan"),
                shock=s["tr"][-1]/previous_atr if previous_atr > 0 else float("nan"), atr_rank=rank)
        peers = [f["ret24"] for f in fields.values() if math.isfinite(f["ret24"])]
        peer = float(np.median(peers)) if peers else float("nan")
        for symbol, f in fields.items():
            config, rule = choices[symbol]["base_config"], choices[symbol]["rule"]
            f["peer"] = peer
            mask = stamp >= start and all(f[key] >= config[limit] for key, limit in (
                ("range", "range_floor"), ("ret24", "ret_floor"), ("slope", "slope_floor"),
                ("flow", "flow_floor"), ("rvol", "rvol_floor"), ("peer", "peer_floor")))
            mask &= not config["ema_gate"] or f["close_ema"] > 0
            mask &= f["upper"] >= .25 or f["loc"] <= .75
            mask &= f["atr_rank"] >= .65 or f["shock"] >= 1.2
            for name, limit in rule.items():
                if name in {"name", "prior_shift"} or limit is None:
                    continue
                key, bound = name.rsplit("_", 1)
                mask &= math.isfinite(f[key]) and (f[key] >= limit if bound == "min" else f[key] <= limit)
            for gate in exclusions:
                if gate["scope"] not in {"ALL", symbol}:
                    continue
                parts = []
                for cond in gate["conditions"]:
                    key = cond["feature"].removeprefix("signal_")
                    if key not in f or cond["operator"] not in {"ge", "le"}:
                        raise ValueError("CAPABILITY_REQUIRED: streaming exclusion feature")
                    value = f[key]
                    parts.append(math.isfinite(value) and (value >= cond["threshold"] if cond["operator"] == "ge" else value <= cond["threshold"]))
                if not parts or gate["mode"] not in {"and", "or"}:
                    raise ValueError("invalid streaming exclusion")
                mask &= not (all(parts) if gate["mode"] == "and" else any(parts))
            row = raw_rows[symbol]
            output[symbol].append({**{k: row[k] for k in ("open", "high", "low", "close", "volume")},
                "setup": bool(mask), "context_available": bool(contexts[symbol]),
                "oi6": f["oi6"] if math.isfinite(f["oi6"]) else 0.,
                "shock": f["shock"] if math.isfinite(f["shock"]) else 0.})
    return {s: pd.DataFrame(rows, index=clock) for s, rows in output.items()}


def execute(root, parent, experiment_id):
    root = Path(root)
    plan = copy.deepcopy(parent)
    plan.update(experiment_id=experiment_id, change_scope=["validation"],
        question="Does a raw one-row stream reproduce every frozen LONG bar without access to future observations?",
        hypothesis="Full-scope stream masks/context and consumed numerical extension features agree with selected raw execution.",
        falsification="Any all-bar mask/context mismatch or unimplemented recipe capability rejects numerical non-anticipation; absent receipts remain NOT_VALIDATED.")
    plan.pop("financial_validation_schedule", None)
    paths = {r["path"] for r in plan["inputs"] if r.get("role") == "code"} | {
        SOURCE_PATH, "research/validation/financial_long_independent.py", "research/validation/economic_assessment.py",
        "research/validation/long_reference.py", "analysis/strategy_factory/registered_short_raw_reference.py"}
    plan["inputs"] = [r for r in plan["inputs"] if r.get("role") != "code"] + [dict(path=p, role="code", sha256=gov.file_hash(root/p)) for p in sorted(paths)]
    plan["causality_diagnostic_protocol"] = dict(method=METHOD, attempts=1, every_bar=True, numerical_tolerance=1e-10,
        source_clock_assumptions="nominal_closed_bar_only_not_observed_receipt", future_rows_access="forbidden")
    runner._publish_json_artifact(root, f"analysis/research_protocol/plans/{experiment_id}/research_plan.json", plan)
    path = gov.register(plan, root)
    reg_ref = dict(path=path.relative_to(root).as_posix(), sha256=gov.file_hash(path))
    outcome = runner.run_registered_trial(root, reg_ref, plan["trial_specs"][0]["trial_id"])
    if outcome["status"] != "RESEARCH_MORE":
        raise ValueError("selected financial execution failed; inspect durable trial outcome")
    base = Path("analysis/research_protocol/financial_causality_replays_v3")/outcome["receipt"]["receipt_hash"]
    claim = dict(registration=reg_ref, selected_result=outcome["result_artifact"], protocol=plan["causality_diagnostic_protocol"], claimed_at=datetime.now(timezone.utc).isoformat())
    if (root/base/"claim.json").exists():
        raise ValueError("causality claim already consumed; no hidden retries")
    claim_ref = runner._publish_json_artifact(root, (base/"claim.json").as_posix(), claim)
    try:
        result = gov._read_verified_json(root, outcome["result_artifact"])
        _, raw = gov._read_verified_bytes(root, result["execution_artifacts"]["engine_frames_snapshot"], "causal full clock")
        expected = deserialize_engine_frames(raw)
        inputs = verify_registered_inputs(root, plan["inputs"])
        _, _, _, tables = rebuild(plan, inputs, expected, include_tables=True)
        source = _json_payload(inputs, _find_ref(plan["inputs"], input_kind="long_signal_source", adapter="LONG"), "LONG recipe")
        gates = _json_payload(inputs, _find_ref(plan["inputs"], input_kind="long_exit_gates", adapter="LONG"), "LONG exclusions")
        actual = stream_frames(tables, source, gates)
        by_symbol = {}
        for symbol, selected in expected.items():
            value = actual[symbol].reindex(selected.index)
            signal = value.setup.astype(bool) != selected.setup.astype(bool)
            context = value.context_available != selected.context_available
            numeric = {k: int((~np.isclose(value[k], selected[k], rtol=0, atol=1e-10)).sum()) for k in ("oi6", "shock")}
            by_symbol[symbol] = dict(bars=len(selected), signal_mismatches=int(signal.sum()), context_mismatches=int(context.sum()),
                consumed_feature_mismatches=numeric, stream_mask_sha256=gov.digest(value.setup.astype(bool).tolist()),
                selected_mask_sha256=gov.digest(selected.setup.astype(bool).tolist()))
        proof = dict(calculation_status="COMPLETED", numerical_status="PASS" if all(
            d["signal_mismatches"] == d["context_mismatches"] == 0 and not any(d["consumed_feature_mismatches"].values()) for d in by_symbol.values()) else "FAIL",
            method=METHOD, by_symbol=by_symbol, consumed_rows_before_each_decision="current_and_past_only",
            future_observations_used=0, observed_receipt_causality="NOT_VALIDATED",
            reason="Every raw bar numerically streamed; historical source receipt availability remains unknown. This is not exhaustive prefix execution-engine proof.")
    except Exception as exc:
        proof = dict(calculation_status="ERROR", numerical_status="NON_COMPARABLE", reason=type(exc).__name__+": "+str(exc))
    proof.update(status="NOT_VALIDATED", registration=reg_ref, selected_result=outcome["result_artifact"], claim=claim_ref,
        finished_at=datetime.now(timezone.utc).isoformat())
    ref = runner._publish_json_artifact(root, (base/"comparison.json").as_posix(), proof)
    print(json.dumps(dict(evidence=ref, comparison=proof), indent=2), flush=True)
    return ref


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base_plan")
    parser.add_argument("--experiment-id", required=True)
    args = parser.parse_args()
    execute(gov.ROOT, gov.read(gov.ROOT/args.base_plan), args.experiment_id)
