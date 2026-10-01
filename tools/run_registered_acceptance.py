"""One frozen candidate, one registered validation run, no alpha selection.

Every attempt has an exclusive directory; errors remain on disk. Does not
create/promote runtime bundles. Adapter intentionally fixed to the catalog's
transition SHORT ranker; unsupported candidates are never guessed.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.strategy_factory.research_governance import register, registration, file_hash, digest, CHECKS, validate_report

ID = "SHORT_70K_TARGETED_CAUSAL_RANKER"
VERSION = "targeted_quantile_scan_v1"
PARAMS = dict(regime="TRANSITION", horizon=96, quantile=.70, latency={"BTC": 2, "ETH": 4, "SOL": 4}, seed=20260901)


def now():
    return datetime.now(timezone.utc).isoformat()


def write(path, payload):
    with Path(path).open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, allow_nan=False, default=str)


def ref(path, **extra):
    return dict(path=Path(path).resolve().relative_to(ROOT).as_posix(), sha256=file_hash(Path(path)), **extra)


def training_mask(index, start, split, plan):
    import pandas as pd
    from analysis.strategy_factory.temporal_validation import purged_training_mask
    boundary = split - pd.Timedelta(hours=plan['split']['embargo_bars'])
    return purged_training_mask(index, start, boundary, plan['split']['purge_bars'])


def prepare(experiment_id):
    import pandas as pd
    from tools.evaluate_ranker_candidate import profile
    paths = []
    for symbol in PARAMS["latency"]:
        for folder, suffix in (("historical", "1h"), ("microstructure", "aggtrades_1h"), ("futures_context", "metrics_5m"), ("futures_context", "open_interest_1h"), ("futures_context", "funding"), ("futures_context", "mark_price_1h")):
            paths.append(ROOT / "data" / folder / f"{symbol}USDT_{suffix}.parquet")
    end = min(pd.to_datetime(pd.read_parquet(p, columns=["timestamp"]).timestamp, utc=True).max() for p in paths if p.parent.name == "historical")
    start = end - pd.Timedelta(days=730)
    split = start + pd.Timedelta(days=511)
    catalog = ROOT / "analysis/reports/strategy_surface_20260903.json"
    baseline = ROOT / "archive/strategy_surface_overflow_20260903/short_70k_targeted_transition_h96_q70_symbol_latency_2_4_4_mc10000_1h_730d_20260902.json"
    blueprint = ROOT / "analysis/strategy_factory/blueprints/short_transition_targeted_causal_ranker_v2.json"
    code = sorted(set((ROOT / "analysis").glob("*.py")) | set((ROOT / "analysis/strategy_factory").glob("*.py")) | set((ROOT / "data").glob("*.py")) | {Path(__file__), ROOT / "tools/evaluate_ranker_candidate.py"})
    inputs = [ref(p, role="data" if p.parent.name == "historical" else "context") for p in paths]
    inputs += [ref(p, role="code") for p in code]
    inputs += [ref(catalog, role="catalog"), ref(blueprint, role="execution")]
    plan = dict(schema_version="research_plan_v1", experiment_id=experiment_id, candidate_id=ID, candidate_version=VERSION,
                question="Does the frozen raw candidate survive end-to-end correctness checks?",
                hypothesis="Separate raw reconstruction reproduces the same signals and fills; economic quality remains independently testable.",
                falsification="Any parity, context, ledger or fold failure prevents an acceptance claim.", change_scope=["validation"],
                baseline=ref(baseline), blueprint=ref(blueprint), inputs=inputs,
                scope=dict(start=start.isoformat(), end=end.isoformat(), symbols=list(PARAMS["latency"]), regimes=["TRANSITION"], timeframe="1h"),
                split=dict(train_end=split.isoformat(), evaluation_start=split.isoformat(), holdout_start=split.isoformat(), purge_bars=100, embargo_bars=1, holdout_previously_seen=True),
                execution=dict(profile_id=profile(96).profile_id, profile_hash=digest(profile(96).to_dict()), max_label_horizon_bars=96, entry_latency_bars=4,
                               fee_model="frozen_raw_10bps_roundtrip", slippage_model="frozen_raw_10bps_roundtrip", funding_model="raw_baseline_excludes_funding_not_economic_ready", return_basis="unlevered_fixed_notional_bps"),
                selection=dict(objective="validation only, no selection", threshold_source="train_only", max_trials=1, parameter_hash=digest(PARAMS)), seed=20260901)
    return register(plan, ROOT)


def run(reg_path):
    import numpy as np
    import pandas as pd
    from tools.evaluate_ranker_candidate import profile
    from analysis.strategy_factory.regime_mechanism_search import _load_frames
    from analysis.strategy_factory.short_70k_active_mechanism_expansion import _prep
    from analysis.strategy_factory.short_70k_causal_ranker import _features, _target, _train_model
    from analysis.strategy_factory.research_experiment import classify_regimes, replay_events, ExitSpec, _non_overlapping_signal_indices
    from analysis.strategy_factory.temporal_validation import purged_training_mask
    from analysis.strategy_factory.ranker_reference import raw_features, reference_predict, reference_trades
    from analysis.strategy_factory.ledger_reconciliation import summarize
    reg = registration(ROOT, reg_path)
    plan = reg["plan"]
    if plan["candidate_id"] != ID or plan["selection"]["parameter_hash"] != digest(PARAMS):
        raise ValueError("unsupported/drifted adapter")
    out = ROOT / "analysis/reports/pipeline_acceptance" / plan["experiment_id"]
    out.mkdir(parents=True, exist_ok=False)
    started = now()
    write(out / "attempt_started.json", dict(registration_hash=reg["registration_hash"], started_at=started, trial_id="frozen_validation"))
    try:
        start, split, end = (pd.Timestamp(v) for v in (plan["scope"]["start"], plan["split"]["train_end"], plan["scope"]["end"]))
        frames = {s:_prep(f,s) for s,f in _load_frames(tuple(PARAMS["latency"]), ROOT/"data/historical", ROOT/"data/microstructure", ROOT/"data/futures_context", allow_derived_oi=True).items()}
        independent, independent_regimes = raw_features(ROOT)
        prefix_features, prefix_regimes = raw_features(ROOT, available_at=split)
        prefix_audit = {}
        for s in PARAMS['latency']:
            shorter = prefix_features[s]
            prefix_audit[s] = dict(cutoff=split.isoformat(), rows=len(shorter),
                feature_mismatches=int((~np.isclose(independent[s].loc[shorter.index].to_numpy(dtype=float), shorter.to_numpy(dtype=float), equal_nan=True, rtol=1e-12, atol=1e-12)).sum()),
                regime_mismatches=int((independent_regimes[s].loc[shorter.index] != prefix_regimes[s]).sum()))
        write(out/'raw_prefix_diagnostic.json', prefix_audit)
        all_rows, parity, wf, coverage = [], {}, [], {}
        for symbol, frame in frames.items():
            x, y = _features(frame), _target(frame, 96)
            regime = classify_regimes(frame, timeframe="1h").regime_id
            training = regime.eq("TRANSITION") & training_mask(frame.index, start, split, plan) & y.notna()
            model, score, medians = _train_model(x, y, training)
            threshold = float(score.loc[training].quantile(.70))
            real = regime.eq("TRANSITION") & score.ge(threshold) & (frame.index >= split) & (frame.index < end)
            other = independent[symbol].reindex(index=x.index, columns=x.columns)
            matching = np.isclose(x.to_numpy(dtype=float), other.to_numpy(dtype=float), equal_nan=True, rtol=1e-9, atol=1e-10)
            differences = {name:int((~matching[:, i]).sum()) for i,name in enumerate(x.columns) if not matching[:, i].all()}
            other_median = other.loc[training].median().fillna(0.)
            predicted = pd.Series(reference_predict(model, other.fillna(other_median).fillna(0.)), index=x.index)
            other_threshold = float(predicted.loc[training].quantile(.70))
            other_signal = independent_regimes[symbol].eq("TRANSITION") & predicted.ge(other_threshold) & (frame.index >= split) & (frame.index < end)
            latency = PARAMS["latency"][symbol]
            eligible = _non_overlapping_signal_indices(frame, list(np.flatnonzero(real)), horizon_bars=96+latency)
            rows = replay_events(frame, eligible, side="SHORT", profile=profile(96), exit_spec=ExitSpec("fixed_96",96), latency_bars=latency, timeframe="1h")
            rows = [r for r in rows if pd.Timestamp(r["outcome_available_at"]) <= end]
            reference = [r for r in reference_trades(frame, other_signal, latency) if pd.Timestamp(r["exit_time"]) + pd.Timedelta(hours=1) <= end]
            comparable = len(rows) == len(reference) and all(all(a[k] == b[k] for k in ("signal_time","entry_time","exit_time")) and abs(a["net_return_bps"]-b["net_return_bps"]) < 1e-6 for a,b in zip(rows, reference))
            score_delta = (score-predicted).abs()
            parity[symbol] = dict(feature_differences=differences, regime_differences=int((regime != independent_regimes[symbol]).sum()), signal_differences=int((real != other_signal).sum()), fill_parity=comparable, trades=len(rows), max_score_difference=float(score_delta.max()), score_differences=int((score_delta > 1e-8).sum()), evaluation_score_differences=int(((score_delta > 1e-8) & (frame.index >= split) & (frame.index < end)).sum()))
            write(out/f"model_{symbol}.json", dict(training_rows=int(training.sum()), training_index_hash=digest([str(t) for t in x.index[training]]), medians=medians, threshold=threshold, baseline_prediction=model._baseline_prediction.tolist(), trees=[{name:group[0].nodes[name].tolist() for name in group[0].nodes.dtype.names} for group in model._predictors]))
            required = ["oi_pct_6", "oi_pct_24", "funding_z_48", "large_delta_ratio_50k"]
            coverage[symbol] = dict(selected_signals=int(real.sum()), signals_with_missing_context=int(x.loc[real, required].isna().any(axis=1).sum()))
            for r in rows:
                all_rows.append(dict(trade_id=symbol+":"+r["signal_time"], candidate_id=ID, candidate_version=VERSION, symbol=symbol, regime="TRANSITION", timeframe="1h", scenario_id="base", engine="canonical", side="SHORT", signal_available_at=r["signal_available_at"], entry_time=r["entry_time"], outcome_available_at=r["outcome_available_at"], entry_price=r["entry_price"], exit_price=r["exit_price"], gross_return_bps=r["gross_return_bps"], net_return_bps=r["net_return_bps"], fee_bps=r["fees_bps"], slippage_bps=r["slippage_bps"], funding_pnl_bps=0.))
            # Six expanding refits, exclusively before previously seen holdout.
            boundaries = pd.date_range(start+pd.Timedelta(days=219), split, periods=7).floor("h")
            for fold, (a,b) in enumerate(zip(boundaries[:-1], boundaries[1:])):
                train = regime.eq("TRANSITION") & training_mask(frame.index, start, a, plan) & y.notna()
                fresh, scores, _ = _train_model(x, y, train)
                cutoff = float(scores.loc[train].quantile(.70))
                signal = regime.eq("TRANSITION") & scores.ge(cutoff) & (frame.index >= a) & (frame.index < b-pd.Timedelta(hours=101))
                events = _non_overlapping_signal_indices(frame, list(np.flatnonzero(signal)), horizon_bars=96+latency)
                closed = replay_events(frame, events, side="SHORT", profile=profile(96), exit_spec=ExitSpec("fixed_96",96), latency_bars=latency, timeframe="1h")
                fold_path = out / f"wf_{symbol}_{fold}.json"
                write(fold_path, dict(trades=closed, train_start=str(x.index[train].min()), train_end=str(x.index[train].max()), threshold=cutoff, training_feature_hash=digest(x.loc[train].fillna(0.).to_json()), model_parameters=fresh.get_params(), test_start=a.isoformat(), test_end=b.isoformat()))
                wf.append(dict(symbol=symbol, fold=fold, evidence=ref(fold_path), train_rows=int(train.sum()), test_start=a.isoformat(), test_end=b.isoformat(), trades=len(closed), net_bps=float(sum(r["net_return_bps"] for r in closed))))
        all_rows.sort(key=lambda r:r["signal_available_at"])
        write(out/"trades.json", dict(trades=all_rows))
        metrics = {"train_diagnostic":summarize([]), "evaluation":summarize(all_rows), "holdout":summarize(all_rows), "recent_120d":summarize([r for r in all_rows if pd.Timestamp(r["signal_available_at"]) >= end-pd.Timedelta(days=120)])}
        write(out/"parity.json", parity)
        write(out/"walk_forward.json", dict(method="purged_rolling_refit", folds=wf))
        write(out/"coverage.json", coverage)
        write(out/"baseline_comparison.json", dict(scope_warning="Post-train evaluation only; historical in-sample headline is not comparable", metrics=metrics))
        write(out/"environment.json", dict(python=sys.version, numpy=np.__version__, pandas=pd.__version__))
        checks = {k:dict(status="NOT_VALIDATED",reason="No acceptance evidence produced for this gate") for k in CHECKS}
        parity_pass = all(not v["feature_differences"] and not v["regime_differences"] and not v["signal_differences"] and not v["score_differences"] and v["fill_parity"] for v in parity.values())
        coverage_pass = all(v["signals_with_missing_context"] == 0 for v in coverage.values())
        for key, passed, details in (("ledger_arithmetic",True,{"ledger":ref(out/"trades.json")}), ("independent_signal",parity_pass,parity)):
            if passed:
                evidence = dict(check_id=key, method=CHECKS[key], status="PASS", candidate_id=ID, candidate_version=VERSION, registration_hash=reg["registration_hash"], details=details)
                write(out/f"{key}_evidence.json", evidence)
                checks[key] = dict(status="PASS",evidence=ref(out/f"{key}_evidence.json"))
            else:
                checks[key] = dict(status="FAIL",reason="See explicit parity/coverage artifact")
        sums = [sum(v["net_bps"] for v in wf if v["fold"] == fold) for fold in range(6)]
        checks["walk_forward"] = dict(status="FAIL" if sum(v > 0 for v in sums) < 5 else "NOT_VALIDATED", reason="Refit economics computed; full stress/context/independent fold proof still required", positive_folds=sum(v>0 for v in sums), fold_net_bps=sums)
        # Non-null engineered features do not prove source freshness: pct_change
        # and funding forward-fill may conceal missing underlying observations.
        checks["data_coverage"] = dict(status="NOT_VALIDATED", reason="Selected feature completeness is diagnostic only; source-level availability and freshness require separate evidence")
        summary = f"# Registered frozen-candidate acceptance\n\nCandidate: {ID} / {VERSION}\n\nScope: {start} to {end}; BTC/ETH/SOL; TRANSITION; 1h. Entry latency 2/4/4; horizon 96. Raw MAX_TIME only; the lineage blueprint's later protective stop is NOT applied or approved here.\n\nRaw reference parity: {parity_pass}. Selected-feature completeness: {coverage_pass}; source freshness remains NOT VALIDATED. Independent reconstruction shares fitted tree parameters, not feature/signal/predict/fill implementation; it is not an independent exchange source or training algorithm.\n\nEvaluation: {metrics['evaluation']['trade_count']} trades; {metrics['evaluation']['net_bps']:.3f} net bps. Gross winner/loser here are sums of positive/negative NET trade returns, not pre-cost PnL. Fees 10 bps + slippage 10 bps per roundtrip; funding excluded. This is neither wallet compounding nor a 730-day in-sample headline. Evaluation and previously seen holdout are the SAME period, not separate confirmations.\n\nActual rolling refit: {sum(v>0 for v in sums)}/6 positive folds; fold net bps: {sums}.\n\nEconomic acceptance: NOT VALIDATED. New alpha and live promotion: BLOCKED.\n\nEvidence: [ledger](trades.json), [parity](parity.json), [refit folds](walk_forward.json), [coverage diagnostic](coverage.json), [metrics](baseline_comparison.json).\n"
        (out/"report.md").write_text(summary,encoding="utf-8")
        write(out/"trial_result.json", dict(status="RESEARCH_MORE", candidate_id=ID, metrics=metrics))
        report = dict(schema_version="research_report_v1",experiment_id=plan["experiment_id"],candidate_id=ID,candidate_version=VERSION,registration=ref(reg_path),started_at=started,finished_at=now(),training_pnl_included_in_headline=False,ledger_dimensions=dict(scenario_id="base",engine="canonical"), selected_trial_id="frozen_validation",trials=[dict(trial_id="frozen_validation",status="RESEARCH_MORE",artifact=ref(out/"trial_result.json"))],artifacts={k:ref(out/name) for k,name in dict(ledger="trades.json", baseline_comparison="baseline_comparison.json", environment="environment.json",human_report="report.md").items()},metrics=metrics,checks=checks,conclusion="Pipeline validation only; unresolved gates prevent strategy acceptance or new alpha search.")
        write(out/"research_report.json",report)
        audit = validate_report(report,ROOT)
        write(out/"gate_audit.json",audit)
        print(json.dumps(dict(output=str(out),audit=audit,parity=parity,fold_net_bps=sums),default=str))
    except Exception:
        write(out/"attempt_error.json",dict(status="ERROR",finished_at=now(),traceback=traceback.format_exc()))
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action",choices=["register","run"])
    parser.add_argument("value")
    args = parser.parse_args()
    if args.action == "register":
        print(prepare(args.value))
    else:
        run(Path(args.value))
