"""Prospectively registered, bar-driven external-engine validation of three references.

Not a search and not a new acceptance. Shared feature/signal mathematics is
intentional; Backtrader independently owns the execution state machine.
Historical trades are read ONLY after engine execution for comparisons.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import traceback
import zipfile

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_name] = "1"
os.environ["NUMBA_DISABLE_JIT"] = "1"

import numpy as np
import pandas as pd

from analysis.strategy_factory import research_governance as governance
from analysis.strategy_factory.backtrader_reference_strategy import run_engine

ROOT = Path(__file__).resolve().parents[2]
SYMBOLS = ("BTC", "ETH", "SOL")
START = pd.Timestamp("2024-08-22T09:00:00Z")
SPLIT = pd.Timestamp("2026-01-15T09:00:00Z")
REFERENCE_END = pd.Timestamp("2026-08-22T09:00:00Z")
END = REFERENCE_END
SIGNAL_START: pd.Timestamp | None = None
SHORT_SOURCE = ROOT / "analysis/reports/regime_mechanism_ls_730d_219d_v1_short_causal_ranker.json"
ARCHIVE = ROOT / "archive/strategy_surface_overflow_20260903"
LONG_SOURCE = ARCHIVE / "long_per_symbol_feature_separator_search_730d_20260828_mc100_top5.json"
LONG_GATES = ARCHIVE / "long_50k_loss_gate_combo_search_730d_20260828.json"
LONG_BASELINE = ROOT / "analysis/reports/long_69k_parent_reconstruction_ledger_20260904.csv"
IDS = ("LONG_FROZEN_CORE_69K", "SHORT_CAUSAL_RANKER_SIDEWAYS_H96", "SHORT_CAUSAL_RANKER_TRANSITION_H96")
_ARG_UNSET = object()


def now():
    return datetime.now(timezone.utc).isoformat()


def rel(path):
    value = Path(path)
    if not value.is_absolute():
        value = ROOT / value
    return str(value.resolve().relative_to(ROOT.resolve())).replace("\\", "/")


def ref(path, role=None):
    value = Path(path)
    if not value.is_absolute():
        value = ROOT / value
    result = dict(path=rel(value), sha256=governance.file_hash(value))
    if role:
        result["role"] = role
    return result


def _root_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def _data_inventory(data_dir: Path, micro_dir: Path, context_dir: Path) -> list[dict]:
    """Return exact replay inputs; directory paths are never hashed as files."""

    refs = []
    for symbol in SYMBOLS:
        key = f"{symbol}USDT"
        for directory, name, role in (
            (data_dir, f"{key}_1h.parquet", "ohlcv_1h"),
            (micro_dir, f"{key}_aggtrades_1h.parquet", "flow_1h"),
            (context_dir, f"{key}_metrics_5m.parquet", "oi_metrics_5m"),
            (context_dir, f"{key}_open_interest_1h.parquet", "oi_1h"),
            (context_dir, f"{key}_funding.parquet", "funding"),
        ):
            path = directory / name
            if path.exists():
                item = ref(path, "data" if role == "ohlcv_1h" else "context")
                item["input_kind"] = role
                refs.append(item)
    manifest = micro_dir / "manifest.json"
    if manifest.exists():
        item = ref(manifest, "context")
        item["input_kind"] = "flow_lineage"
        refs.append(item)
    return refs


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False, default=str)
    return path


def source_recipe():
    # Extract parameters, not trades or accepted entry/exit timestamps.
    source = governance.read(SHORT_SOURCE)
    result = {}
    for candidate, regime in zip(IDS[1:], ("SIDEWAYS_LOWVOL", "TRANSITION")):
        matches = [r for r in source["canonical_validation"] if r["spec"]["experiment_id"] == f"short_70k_causal_ranker_{regime}_96"]
        if len(matches) != 1:
            raise ValueError("ambiguous exact H96 ranker identity")
        result[candidate] = dict(regime=regime, selected_by_symbol=matches[0]["mechanism_research"]["selected_by_symbol"])
    return result


def research_code_files(*, frozen_models: bool) -> list[Path]:
    files = [p for directory in (ROOT/"analysis", ROOT/"data")
             for p in sorted(directory.rglob("*.py"))]
    if frozen_models:
        # These are imports of prepare_short_frozen, not optional runtime logs.
        files.extend(ROOT/path for path in (
            "live_trading/core/frozen_model.py",
            "live_trading/core/entry_schedule.py",
            "live_trading/core/reference_exit.py",
            "live_trading/core/reference_pause.py",
            "live_trading/strategies/three_reference.py",
        ))
    return files


def register_all(out, candidates=IDS, *, data_dir=None, micro_dir=None,
                 context_dir=None, end=None, frozen_model_root=None):
    from analysis.strategy_factory.long_50k_combo_extension_validation import _extension_mix
    recipes = source_recipe()
    recipes[IDS[0]] = dict(choices=governance.read(LONG_SOURCE)["results"][0]["mechanism_research"]["choices"],
                          gates=governance.read(LONG_GATES)["results"][0]["gates"],
                          extensions=_extension_mix("SOL_oi_shock_close_ge_neg100_h96__ETH_none__BTC_shock_h96"))
    recipe_path = write(out / "frozen_recipes.json", recipes)
    snapshots=out/"code_snapshot"
    snapshots.mkdir()
    for path in (Path(__file__),ROOT/"analysis/strategy_factory/backtrader_reference_strategy.py"):
        (snapshots/path.name).write_bytes(path.read_bytes())
    # Hash all transitive local research implementation files, not just a
    # wrapper; no mutable runtime log or credentials are inputs.
    files = [ref(path) for path in research_code_files(frozen_models=frozen_model_root is not None)]
    archive=out/"source_code.zip"
    with zipfile.ZipFile(archive,"x",compression=zipfile.ZIP_DEFLATED) as bundle:
        for item in files:
            bundle.write(ROOT/item["path"],item["path"])
    data_dir = data_dir or ROOT / "data/historical"
    micro_dir = micro_dir or ROOT / "data/microstructure"
    context_dir = context_dir or ROOT / "data/futures_context"
    end = end or END
    data_refs = _data_inventory(data_dir, micro_dir, context_dir)
    if frozen_model_root is not None:
        for candidate in candidates:
            if candidate == IDS[0]:
                continue
            model_dir = frozen_model_root / candidate.lower()
            for symbol in SYMBOLS:
                for suffix in ("production.json", "production.joblib"):
                    path = model_dir / f"{symbol}_{suffix}"
                    if path.exists():
                        item = ref(path, "context")
                        item["input_kind"] = "frozen_production_model"
                        data_refs.append(item)
    sources = write(out/"source_inventory.json", dict(code=files, data=data_refs))
    registrations = {}
    for index, candidate in enumerate(IDS):
        if candidate not in candidates:
            continue
        long = index == 0
        blueprint = dict(candidate_id=candidate, validation_only=True,
                         market_mechanism="Frozen relaxed LONG structure/context recipe" if long else "Frozen per-symbol H96 HistGradientBoosting SHORT causal-ranker recipe",
                         setup=dict(recipe=ref(recipe_path), key=candidate),
                         trigger="Every closed-bar setup, not a historical accepted-trade list",
                         confirmation="Frozen signal/context equations; no new thresholds",
                         invalidation="Per-symbol lifecycle occupied, loss pause (LONG), missing/gapped data",
                         exit_model="H48 checkpoint BTC/SOL extension H96, ETH H48" if long else "H96 MAX_TIME; no stop or target in this raw reference",
                         risk_model="Unit quantity, unlimited diagnostic cash; gross normalized to entry notional, minus fixed 20bps. No leverage/wallet claim.",
                         validation_gates="External strategy execution, per-trade comparison; scientific checks separate and unresolved")
        blueprint_path = write(out/f"{candidate.lower()}_blueprint.json", blueprint)
        config = dict(delay=4 if long else 0, horizon=48 if long else 96, raw_stop=None, cost_bps=20,
                      signal_start=(SIGNAL_START or START).isoformat(),
                      lifecycle_reset_at_signal_start=SIGNAL_START is not None,
                      same_close_exit="Backtrader COC benchmark only, not guaranteed executable fill",
                      variants=["legacy_recipe_close", "accepted_lifecycle_close", "legacy_recipe_next_open"] if long else (["runtime_frozen_close", "runtime_frozen_next_open"] if frozen_model_root is not None else ["legacy_fit_close", "purged_fit_oos_close", "legacy_fit_next_open"]),
                      legacy_fit_warning="Unpurged full-training reconstruction is diagnostic and is NOT causal OOS acceptance",
                      purge_control="96+1h forward labels strictly available before train_end; fixed original quantile, no selection")
        plan = dict(schema_version="research_plan_v1", experiment_id=f"{out.name}_{index}", candidate_id=candidate,
                    candidate_version="long_69k_parent_core_v1" if long else ("three_reference_runtime_prepare_v1" if frozen_model_root is not None else "short_70k_causal_ranker_v1"),
                    question="Does a bar-driven Backtrader implementation execute the frozen reference without prescribed trade timestamps?",
                    hypothesis="External engine scheduling/fills reproduce the reference or expose concrete contract differences.",
                    falsification="Any signal/entry/exit/price/count discrepancy rejects exact parity; no baseline refreeze.",
                    change_scope=["validation"], baseline=ref(LONG_BASELINE if long else SHORT_SOURCE), blueprint=ref(blueprint_path),
                    inputs=data_refs+[ref(recipe_path,"context"),ref(sources,"code"),ref(LONG_SOURCE if long else SHORT_SOURCE,"context"),
                                      ref(LONG_GATES if long else SHORT_SOURCE,"context"),ref(snapshots/Path(__file__).name,"code"),
                                      ref(snapshots/"backtrader_reference_strategy.py","execution"),
                                      ref(ROOT/"analysis/reports/strategy_surface_20260903.json","catalog")],
                    scope=dict(symbols=list(SYMBOLS), regimes=["SIDEWAYS_LOWVOL","TRANSITION"] if long else [recipes[candidate]["regime"]],timeframe="1h",start=START.isoformat(),end=end.isoformat(),
                               signal_start=(SIGNAL_START or START).isoformat()),
                    split=dict(train_end=SPLIT.isoformat(), evaluation_start=SPLIT.isoformat(),holdout_start=SPLIT.isoformat(),purge_bars=100 if long else 96,embargo_bars=0,holdout_previously_seen=True),
                    execution=dict(profile_id="bar_driven_bt_raw_reference_v1",profile_hash=governance.digest(config),max_label_horizon_bars=96,entry_latency_bars=4 if long else 0,
                                   fee_model="10bps_roundtrip_translation",slippage_model="10bps_roundtrip_translation",funding_model="excluded_raw_reference_diagnostic",return_basis="unlevered_fixed_notional_bps"),
                    selection=dict(objective="validate fixed recipe, do not maximize PnL",threshold_source="train_only",max_trials=3,parameter_hash=governance.digest(dict(recipe=recipes[candidate],config=config))),
                    seed=20260901, diagnostic_contract=config)
        write(out/f"{candidate.lower()}_plan.json", plan)
        registrations[candidate] = governance.register(plan)
        print("REGISTERED", candidate, flush=True)
    return recipes, registrations, sources


def prepare_long(
    raw,
    *,
    source_payload=None,
    gates_payload=None,
    start=_ARG_UNSET,
    end=_ARG_UNSET,
    signal_start=_ARG_UNSET,
):
    from analysis.strategy_factory.long_50k_trade_autopsy import _choice_masks
    from analysis.strategy_factory.long_50k_loss_gate_combo_search import _apply
    from analysis.strategy_factory.long_50k_multiscope_extension_search import _arrays

    source = governance.read(LONG_SOURCE) if source_payload is None else source_payload
    gates = governance.read(LONG_GATES) if gates_payload is None else gates_payload
    start_at = START if start is _ARG_UNSET else pd.Timestamp(start)
    end_at = END if end is _ARG_UNSET else pd.Timestamp(end)
    signal_start_at = SIGNAL_START if signal_start is _ARG_UNSET else signal_start
    if signal_start_at is not None and not isinstance(signal_start_at, pd.Timestamp):
        signal_start_at = pd.Timestamp(signal_start_at)

    masks = _choice_masks(raw, source)
    arrays = _arrays(raw)
    for gate in gates["results"][0]["gates"]:
        _apply(masks, arrays, gate)
    frames = {}
    for symbol, frame in raw.items():
        value = frame[["open","high","low","close","volume"]].copy()
        value["setup"] = np.asarray(masks[symbol], dtype=float)
        # The frozen extension gate treats non-finite context as "condition
        # unavailable".  Backtrader requires numeric feed columns, so encode
        # unavailable OI/shock values as a neutral zero that cannot satisfy
        # the positive extension thresholds.  Do not forward-fill or invent
        # an observation across a data gap.
        for name in ("oi6", "shock"):
            series = pd.Series(arrays[symbol][name], index=frame.index, dtype="float64")
            value[name] = series.replace([np.inf, -np.inf], np.nan).fillna(0.0)
        if signal_start_at is not None:
            value.loc[value.index < signal_start_at, "setup"] = 0.0
        frames[symbol] = value.loc[start_at:end_at].copy()
    return frames


def prepare_short(raw, recipe, purged=False):
    from analysis.strategy_factory.short_70k_causal_ranker import _features, _target, _train_model, _prep, classify_regimes
    frames, training = {}, {}
    for symbol, source in raw.items():
        frame = _prep(source, symbol)
        regime = classify_regimes(frame,timeframe="1h")["regime_id"].eq(recipe["regime"])
        x, y = _features(frame), _target(frame, 96)
        train = regime & (frame.index>=START) & (frame.index<SPLIT) & y.notna()
        leaked = train & (frame.index+pd.Timedelta(hours=97)>=SPLIT)
        if purged:
            train &= frame.index+pd.Timedelta(hours=97)<SPLIT
        _, scores, _ = _train_model(x,y,train)
        selected = recipe["selected_by_symbol"][symbol]
        recalculated = float(scores.loc[train].quantile(selected["quantile"]))
        threshold = recalculated if purged else float(selected["threshold"])
        signal = regime & (scores>=threshold) & (frame.index>= (SPLIT if purged else START)) & (frame.index<END)
        value = frame[["open","high","low","close","volume"]].copy()
        value["setup"] = signal.astype(float)
        value["oi6"], value["shock"] = 0.0, 0.0
        if SIGNAL_START is not None:
            value.loc[value.index < SIGNAL_START, "setup"] = 0.0
        frames[symbol] = value.loc[START:END].copy()
        training[symbol] = dict(train_rows=int(train.sum()), historical_boundary_crossing_labels=int(leaked.sum()),purged=purged,
                                frozen_quantile=selected["quantile"], frozen_threshold=selected["threshold"], used_threshold=threshold,
                                reconstructed_threshold=recalculated, threshold_drift=recalculated-float(selected["threshold"]),
                                all_setup_bars=int(signal.sum()), in_sample_predictions_are_diagnostic=True)
        print("MODEL", recipe["regime"], symbol, "purged",purged,flush=True)
    return frames, training


def prepare_short_frozen(raw, recipe, candidate, model_root):
    """Replay the exact production models already used by the shadow bundle.

    No fit, threshold recomputation, or median selection happens here.  The
    model metadata and sibling joblib are hash-verified before inference so
    the resulting signal membership is comparable to the live adapter.
    """

    from analysis.strategy_factory.short_70k_causal_ranker import _prep, classify_regimes
    from live_trading.core.frozen_model import load_frozen_model, predict_frozen
    from live_trading.strategies.three_reference import short_features

    frames, audit = {}, {}
    model_dir = Path(model_root) / candidate.lower()
    for symbol, source in raw.items():
        metadata_path = model_dir / f"{symbol}_production.json"
        model_path = model_dir / f"{symbol}_production.joblib"
        if not metadata_path.exists() or not model_path.exists():
            raise FileNotFoundError(f"missing frozen production model for {candidate}/{symbol}")
        metadata = governance.read(metadata_path)
        reference = {"path": metadata_path.name, "sha256": governance.file_hash(metadata_path)}
        model, verified = load_frozen_model(
            model_dir,
            reference,
            candidate_id=candidate,
            candidate_version=metadata["candidate_version"],
            symbol=symbol,
            feature_schema_hash=metadata["feature_schema_hash"],
            decision_at=END.isoformat(),
        )
        frame = _prep(source, symbol)
        features = short_features(frame)
        scores, accepted = predict_frozen(model, verified, features)
        regime = classify_regimes(frame, timeframe="1h")["regime_id"].eq(recipe["regime"])
        decision_at = frame.index + pd.Timedelta(hours=1)
        available = pd.Timestamp(verified["inference_start"])
        signal = pd.Series(accepted, index=frame.index, dtype=bool)
        signal &= regime & (decision_at >= available) & (frame.index < END)
        value = frame[["open", "high", "low", "close", "volume"]].copy()
        value["setup"] = signal.astype(float)
        value["oi6"], value["shock"] = 0.0, 0.0
        if SIGNAL_START is not None:
            value.loc[value.index < SIGNAL_START, "setup"] = 0.0
        frames[symbol] = value.loc[START:END].copy()
        audit[symbol] = dict(
            model_purpose=verified["model_purpose"],
            model_sha256=governance.file_hash(model_path),
            metadata_sha256=governance.file_hash(metadata_path),
            fit_cutoff=verified["fit_cutoff"],
            inference_start=verified["inference_start"],
            threshold=float(verified["threshold"]),
            accepted_bars=int(signal.sum()),
        )
    return frames, audit


def preflight_frozen_availability(candidates, model_root, end):
    """Reject an impossible historical inference window before registration."""
    for candidate in candidates:
        if candidate == IDS[0]:
            continue
        for symbol in SYMBOLS:
            model_dir = model_root / candidate.lower()
            metadata_path = model_dir / f"{symbol}_production.json"
            model_path = model_dir / f"{symbol}_production.joblib"
            if not metadata_path.is_file() or not model_path.is_file():
                raise FileNotFoundError(f"missing frozen production model for {candidate}/{symbol}")
            metadata = governance.read(metadata_path)
            if metadata.get("candidate_id") != candidate or metadata.get("candidate_version") != "three_reference_runtime_prepare_v1" or metadata.get("symbol") != symbol:
                raise ValueError(f"frozen model identity mismatch for {candidate}/{symbol}")
            available = pd.Timestamp(metadata["inference_start"])
            if available.tzinfo is None:
                raise ValueError(f"frozen model availability lacks timezone for {candidate}/{symbol}")
            if pd.Timestamp(end) <= available:
                raise ValueError(f"requested end {end} precedes usable inference for {candidate}/{symbol} at {available}; historical 730d results require a separately fitted point-in-time model, not this production artifact")


def summarize(rows):
    ordered = sorted(rows,key=lambda r:(r["outcome_available_at"],r["symbol"]))
    values = np.array([r["net_return_bps"] for r in ordered],dtype=float)
    # Simultaneous closes grouped, so lexicographic symbol order cannot inflate DD.
    grouped = {}
    for row in ordered:
        grouped[row["outcome_available_at"]] = grouped.get(row["outcome_available_at"],0)+row["net_return_bps"]
    curve = np.r_[0.,np.cumsum(list(grouped.values()))]
    wins, losses = float(values[values>0].sum()), float(values[values<0].sum())
    return dict(return_basis="unlevered_fixed_notional_bps",trade_count=len(rows),net_bps=float(values.sum()),
                gross_winner_bps=wins,gross_loser_bps=losses,max_dd_bps=float(np.max(np.maximum.accumulate(curve)-curve)),
                profit_factor=wins/-losses if losses else None)


def historical_reference(candidate):
    if candidate == IDS[0]:
        rows = pd.read_csv(LONG_BASELINE).to_dict("records")
        return dict(version="long_69k_parent_core_v1", start=START, end=REFERENCE_END,
                    rows=[dict(symbol=r["symbol"],signal_time=r["signal_time"],entry_time=r["parent_entry_time"],exit_time=r["parent_exit_time"],
                               entry_price=r["parent_entry_price"],net_return_bps=r["parent_net_return_bps"]) for r in rows])
    regime = "SIDEWAYS_LOWVOL" if candidate == IDS[1] else "TRANSITION"
    source = governance.read(SHORT_SOURCE)
    matched = next(r for r in source["canonical_validation"] if r["spec"]["experiment_id"]==f"short_70k_causal_ranker_{regime}_96")
    return dict(version=matched["spec"]["candidate_version"],
                start=pd.Timestamp(source["scope"]["scope_start"]), end=pd.Timestamp(source["scope"]["scope_end"]),
                rows=matched["trades"])


def compare(actual, reference, *, actual_version, actual_start, actual_end):
    """Compare like-for-like strategy versions on the reference's time scope.

    Extra trades from an extended run are reported separately, never counted
    as an exact-parity failure of an earlier reference window.
    """
    expected = reference["rows"]
    start, end = pd.Timestamp(reference["start"]), pd.Timestamp(reference["end"])
    scope = dict(reference_version=reference["version"], actual_version=actual_version,
                 reference_start=start.isoformat(), reference_end=end.isoformat(),
                 actual_start=pd.Timestamp(actual_start).isoformat(), actual_end=pd.Timestamp(actual_end).isoformat())
    if actual_version != reference["version"]:
        return dict(status="NOT_COMPARABLE", reason="candidate_version_mismatch", **scope,
                    expected_count=len(expected), actual_count=len(actual),
                    expected_net_bps=sum(float(r["net_return_bps"]) for r in expected),
                    actual_net_bps=sum(float(r["net_return_bps"]) for r in actual),
                    changed=[], unexpected=[], missing=[])
    if pd.Timestamp(actual_start) > start or pd.Timestamp(actual_end) < end:
        return dict(status="NOT_COMPARABLE", reason="reference_window_not_covered", **scope,
                    expected_count=len(expected), actual_count=len(actual),
                    expected_net_bps=sum(float(r["net_return_bps"]) for r in expected),
                    actual_net_bps=sum(float(r["net_return_bps"]) for r in actual),
                    changed=[], unexpected=[], missing=[])
    in_scope = [r for r in actual if start <= pd.Timestamp(r["signal_time"]) < end and pd.Timestamp(r["exit_time"]) < end]
    outside = [r for r in actual if not (start <= pd.Timestamp(r["signal_time"]) < end and pd.Timestamp(r["exit_time"]) < end)]
    boundary_crossing = [r for r in outside if start <= pd.Timestamp(r["signal_time"]) < end]
    def key(row):
        return row["symbol"], pd.Timestamp(row["signal_time"]).isoformat()
    left, right = {key(r):r for r in in_scope}, {key(r):r for r in expected}
    actual_duplicate_count = len(in_scope) - len(left)
    reference_duplicate_count = len(expected) - len(right)
    changed = []
    for k in sorted(left.keys()&right.keys()):
        a,b=left[k],right[k]
        fields = []
        for field in ("entry_time","exit_time"):
            if pd.Timestamp(a[field]) != pd.Timestamp(b[field]): fields.append(field)
        for field in ("entry_price","net_return_bps"):
            if abs(float(a[field])-float(b[field]))>1e-6: fields.append(field)
        if fields: changed.append(dict(key=k,fields=fields,actual=a,expected=b))
    return dict(status="PASS" if not changed and left.keys()==right.keys() and not actual_duplicate_count and not reference_duplicate_count else "FAIL", **scope,
                expected_count=len(expected),actual_count=len(in_scope),
                actual_duplicate_count=actual_duplicate_count, reference_duplicate_count=reference_duplicate_count,
                expected_net_bps=sum(float(r["net_return_bps"]) for r in expected),
                actual_net_bps=sum(float(r["net_return_bps"]) for r in in_scope),
                outside_reference_count=len(outside), outside_reference_net_bps=sum(float(r["net_return_bps"]) for r in outside),
                boundary_crossing_count=len(boundary_crossing),
                changed=changed,
                unexpected=[left[k] for k in sorted(left.keys()-right.keys())],missing=[right[k] for k in sorted(right.keys()-left.keys())])


def legacy_short_causality_failure(candidate, selected_variant):
    if candidate in IDS[1:] and selected_variant in {"legacy_fit_close", "legacy_fit_next_open"}:
        return dict(status="FAIL", reason="Historical ranker fit used labels extending beyond training cutoff and applied fitted model to its own training bars. See explicit purged OOS diagnostic; full sample is not OOS alpha.")
    return None


def protocol_report(out,candidate,registration,started,trials,results,environment):
    reg=governance.read(registration); plan=reg["plan"]
    successful = next((name for name in results if "trades" in results[name]),None)
    rows = results[successful]["trades"] if successful else []
    ledger_path=out/f"{candidate.lower()}_trades.parquet"
    pd.DataFrame(rows).to_parquet(ledger_path,index=False)
    metrics = {"train_diagnostic":summarize([r for r in rows if pd.Timestamp(r["signal_time"])<SPLIT]),
               "evaluation":summarize([r for r in rows if pd.Timestamp(r["signal_time"])>=SPLIT]),
               "holdout":summarize([r for r in rows if pd.Timestamp(r["signal_time"])>=SPLIT]),
               "recent_120d":summarize([r for r in rows if pd.Timestamp(r["signal_time"])>=END-pd.Timedelta(days=120)])}
    comparison=compare(rows,historical_reference(candidate),actual_version=plan["candidate_version"],
                       actual_start=plan["scope"].get("signal_start", plan["scope"]["start"]),
                       actual_end=plan["scope"]["end"]) if successful else dict(status="ERROR")
    comparison_path=write(out/f"{candidate.lower()}_comparison.json",comparison)
    human_path=out/f"{candidate.lower()}.md"
    lines=[f"# {candidate}","","Bar-driven Backtrader strategy execution. No historical entry/exit list supplied to engine.","",
           "| Variant | Closed trades | Net bps (diagnostic) | PF | DD bps |","|---|---:|---:|---:|---:|"]
    for name,result in results.items():
        if "trades" not in result:
            lines.append(f"| {name} | ERROR | — | — | — |")
            continue
        m=summarize(result["trades"])
        lines.append(f"| {name} | {m['trade_count']} | {m['net_bps']:,.3f} | {m['profit_factor']} | {m['max_dd_bps']:,.3f} |")
    lines += ["",f"Historical reference-window comparison: **{comparison['status']}**.",
              f"Reference version: {comparison.get('reference_version', 'unknown')}; run version: {plan['candidate_version']}."
              + (f" Reason: {comparison['reason']}." if comparison.get("reason") else "")
              + (f" Later/out-of-window trades: {comparison['outside_reference_count']} (net {comparison['outside_reference_net_bps']:.3f} bps)." if "outside_reference_count" in comparison else ""),"",
              "Full-sample numbers are diagnostic and must not be read as achievable wallet returns. A legacy SHORT fit, when selected, includes training-period predictions; the frozen production model is only inferable after its recorded availability time.","",
              "LONG legacy opportunity reservations include skipped opportunities; the actual-only lifecycle is an explicit comparison. Same-close COC fills are a benchmark assumption; next-open variants test this assumption. No stop/TP has been added to a raw reference that did not have one.","",
              "Shared signal/feature formulas, distinct Backtrader order/state engine. This is NOT independent feature implementation, fresh holdout, economic stress approval, or live/shadow authorization.","",
              f"[Per-trade comparison]({comparison_path.name}) · [Engine trials]({candidate.lower()}_trials.json)",""]
    human_path.write_text("\n".join(lines),encoding="utf-8")
    selected_trial_id=successful or trials[0]["trial_id"]
    report=dict(schema_version="research_report_v1",experiment_id=plan["experiment_id"],candidate_id=candidate,candidate_version=plan["candidate_version"],
                registration=ref(registration),started_at=started,finished_at=now(),training_pnl_included_in_headline=False,
                conclusion="External-engine strategy replay complete where trials succeeded. Historical mismatches and legacy training leakage are reported, not patched away. No scientific acceptance or promotion.",
                trials=trials,selected_trial_id=selected_trial_id,artifacts=dict(ledger=ref(ledger_path),baseline_comparison=ref(comparison_path),environment=ref(environment),human_report=ref(human_path)),metrics=metrics,
                checks={key:dict(status="NOT_VALIDATED",reason="Not an acceptance test in this bounded external-engine execution comparison; prior PASS claims are not inherited.") for key in governance.CHECKS})
    causality_failure = legacy_short_causality_failure(candidate, successful)
    if causality_failure is not None:
        report["checks"]["causality"] = causality_failure
    report_path=write(out/f"{candidate.lower()}_research_report.json",report)
    audit=governance.validate_report(report)
    write(out/f"{candidate.lower()}_report_contract.json",audit)
    return dict(candidate_id=candidate,candidate_version=plan["candidate_version"],
                evidence_kind="raw_signal_backtrader_shared_signal_implementation",
                historical_parity=comparison["status"],
                variants={name:summarize(r["trades"]) if "trades" in r else dict(status="ERROR",error=r["error"]) for name,r in results.items()},
                evaluation=metrics["evaluation"],report=ref(report_path),contract=audit["status"])


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--run-id",required=True)
    parser.add_argument("--candidate",choices=IDS)
    parser.add_argument("--end", default=None, help="exclusive UTC 1h boundary; defaults to the frozen 2026-08-22 boundary")
    parser.add_argument("--signal-start", default=None,
                        help="optional UTC signal/lifecycle reset boundary; features still use all prior history")
    parser.add_argument("--data-dir", default="data/historical")
    parser.add_argument("--micro-dir", default="data/microstructure")
    parser.add_argument("--context-dir", default="data/futures_context")
    parser.add_argument("--frozen-model-root", default=None,
                        help="directory containing candidate production model artifacts; disables refit for exact shadow membership replay")
    args=parser.parse_args()
    if not args.run_id.replace("_","").isalnum(): raise ValueError("invalid run id")
    global END, SIGNAL_START
    if args.end is not None:
        parsed_end = pd.Timestamp(args.end)
        if parsed_end.tzinfo is None:
            parsed_end = parsed_end.tz_localize("UTC")
        END = parsed_end.tz_convert("UTC")
    if END <= START:
        raise ValueError("end must be after frozen start")
    if args.signal_start is not None:
        parsed_start = pd.Timestamp(args.signal_start)
        if parsed_start.tzinfo is None:
            parsed_start = parsed_start.tz_localize("UTC")
        SIGNAL_START = parsed_start.tz_convert("UTC")
        if SIGNAL_START >= END:
            raise ValueError("signal-start must be before end")
    data_dir, micro_dir, context_dir = (_root_path(args.data_dir), _root_path(args.micro_dir), _root_path(args.context_dir))
    frozen_model_root = _root_path(args.frozen_model_root) if args.frozen_model_root else None
    for required in (data_dir, micro_dir, context_dir):
        if not required.exists():
            raise FileNotFoundError(required)
    if frozen_model_root is not None and not frozen_model_root.exists():
        raise FileNotFoundError(frozen_model_root)
    candidates=(args.candidate,) if args.candidate else IDS
    if frozen_model_root is not None:
        preflight_frozen_availability(candidates, frozen_model_root, END)
    out=ROOT/"analysis/reports"/args.run_id
    out.mkdir(parents=True,exist_ok=False)
    recipes,registrations,inventory=register_all(out,candidates,data_dir=data_dir,micro_dir=micro_dir,context_dir=context_dir,end=END,frozen_model_root=frozen_model_root)
    started=now()
    import backtrader, sklearn
    environment=write(out/"environment.json",dict(started_at=started,python=sys.version,platform=platform.platform(),backtrader=backtrader.__version__,sklearn=sklearn.__version__,sources=ref(inventory)))
    from analysis.strategy_factory.regime_mechanism_search import _load_frames
    print("LOAD raw OHLCV + historical OI/funding/flow",flush=True)
    raw=_load_frames(SYMBOLS,data_dir,micro_dir,context_dir,allow_derived_oi=True)
    summaries=[]
    for candidate in candidates:
        print("START",candidate,flush=True)
        trials,results=[],{}
        long=candidate==IDS[0]
        variants=("legacy_recipe_close","accepted_lifecycle_close","legacy_recipe_next_open") if long else (("runtime_frozen_close","runtime_frozen_next_open") if frozen_model_root is not None else ("legacy_fit_close","purged_fit_oos_close","legacy_fit_next_open"))
        cached=None
        for name in variants:
            try:
                print("PREPARE",candidate,name,flush=True)
                if long:
                    if cached is None: cached=prepare_long(raw)
                    frames=cached; training={}
                    config=dict(side="LONG",delay=4,horizon=48,extensions=recipes[candidate]["extensions"],loss_pause=True,legacy_reservations=name!="accepted_lifecycle_close")
                else:
                    if frozen_model_root is not None:
                        if cached is None:
                            cached=prepare_short_frozen(raw,recipes[candidate],candidate,frozen_model_root)
                        frames,training=cached
                    elif name=="purged_fit_oos_close":
                        frames,training=prepare_short(raw,recipes[candidate],purged=True)
                    else:
                        if cached is None: cached=prepare_short(raw,recipes[candidate])
                        frames,training=cached
                    config=dict(side="SHORT",delay=0,horizon=96)
                print("ENGINE",candidate,name,{s:len(f) for s,f in frames.items()},flush=True)
                result=run_engine(frames,exit_mode="next_open" if name.endswith("next_open") else "close",**config)
                result["training"] = training
                result["summary"] = summarize(result["trades"])
                result["decision_hash"] = governance.digest(dict(trades=result["trades"],events=result["events"]))
                print("DONE",candidate,name,result["summary"],flush=True)
                status="RESEARCH_MORE"
            except Exception as exc:
                result=dict(error=f"{type(exc).__name__}: {exc}",traceback=traceback.format_exc());status="ERROR"
                print("ERROR",candidate,name,result["error"],flush=True)
            results[name]=result
            path=write(out/f"{candidate.lower()}_{name}.json",result)
            trials.append(dict(trial_id=name,status=status,artifact=ref(path)))
        write(out/f"{candidate.lower()}_trials.json",dict(trials=trials))
        summaries.append(protocol_report(out,candidate,registrations[candidate],started,trials,results,environment))
    # Verify sources did not change while the engines were running.
    inv=governance.read(inventory)
    drift=[r["path"] for r in inv["code"]+inv["data"] if governance.file_hash(ROOT/r["path"])!=r["sha256"]]
    summary=dict(schema_version="three_reference_bar_driven_backtrader_v1",started_at=started,finished_at=now(),source_drift=drift,
                 results=summaries,live_eligibility="BLOCKED",shadow_approval=False,
                 scope_correction="Earlier independent_raw_engine_replay supplied historical entry/exit events; it was scheduled fill accounting, not full strategy execution. Its post-run registration cannot be called prospective.")
    write(out/"summary.json",summary)
    (out/"README.md").write_text("# External-engine strategy replay\n\n"+"\n".join(f"- [{r['candidate_id']}]({r['candidate_id'].lower()}.md): reference-window parity {r['historical_parity']}" for r in summaries)+"\n\nNo acceptance or promotion. Full-sample returns are diagnostic. See summary.json for source drift and all variants.\n",encoding="utf-8")
    write(out/"manifest.json",dict(files=[ref(p) for p in sorted(out.iterdir()) if p.is_file()],source_inventory=ref(inventory)))
    print("COMPLETE",out,flush=True)


if __name__=="__main__": main()
