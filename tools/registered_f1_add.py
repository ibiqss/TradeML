"""One registered CROWD sizing overlay on the maintained daily evaluator.

Run as python -m tools.registered_f1_add PLAN REGISTRATION OUT. The existing
F1 book, paired evaluator and governance receipt/report contract are reused.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

from analysis.strategy_factory import research_governance as gov
from analysis.strategy_factory.trial_receipts import (
    claim_trial, record_trial_outcome, seal_trial_receipts, trial_dispatch_lock,
)
from tools import research_eval as evaluator
from tools.registered_daily_overlay import BASIS, _append_ledger, _json, _now, _ref, _within, _zero_metrics


ROOT = Path(__file__).resolve().parents[1]
CANDIDATE = "CROWD_F1_DAY2_ADD"
TRIAL = "day2_add"
ADAPTER = "registered_f1_day2_add_v1"
RULE = {"baseline": "CROWD_F1", "additional_fraction": 0.5, "portfolio_gross_cap": 1.0,
        "trigger": "second_decision_only_first_24h_close_move_strictly_in_f1_direction",
        "additional_hold_hours": 24, "risk_match": "freeze_selection_daily_volatility_scale_for_seen_test"}


def added_targets(base, closes):
    """Add only once per episode, with proportional clipping of simultaneous adds.

    Inputs and output are pre-allocation targets. One unit equals a third of
    the common portfolio notional. Missing endpoints cannot authorize an add.
    """
    side = np.sign(base)
    prev = side.shift(1, fill_value=0)
    second = side.ne(0) & side.eq(prev) & prev.ne(side.shift(2, fill_value=0))
    move = closes.pct_change(fill_method=None) * side
    eligible = second & move.gt(0) & np.isfinite(move)
    request = base.mul(RULE["additional_fraction"]).where(eligible, 0.0)
    headroom = (RULE["portfolio_gross_cap"] / evaluator.COIN_WEIGHT - base.abs().sum(axis=1)).clip(lower=0)
    requested_gross = request.abs().sum(axis=1)
    fraction = (headroom / requested_gross.where(requested_gross.gt(0))).clip(upper=1).fillna(0)
    return request.mul(fraction, axis=0), eligible


def evaluate(plan):
    import crowd_context_all as ca
    import crowd_economics as ce
    import research_core as rc

    profile = plan["execution"]["profile_id"]
    costs = rc.use_costs(profile)
    lab = rc.lab()
    base = pd.DataFrame({s: rc.crowd_targets(s) for s in ca.REF})
    closes = pd.DataFrame({s: lab.fr[s]["close"].reindex(base.index) for s in ca.REF})
    extra, eligible = added_targets(base, closes)
    added = base + extra
    train_end = pd.Timestamp(plan["split"]["train_end"])
    if base.loc[base.index < train_end].ne(0).any().any():
        raise ValueError("registered warm-up contains nonzero F1 targets")
    if added.abs().sum(axis=1).max() * evaluator.COIN_WEIGHT > 1 + 1e-12:
        raise ValueError("portfolio target breaches the preregistered gross cap")
    start = pd.Timestamp(plan["split"]["evaluation_start"])
    seen_start = pd.Timestamp(plan["split"]["holdout_start"])
    end = pd.Timestamp(plan["scope"]["end"])
    window = pd.date_range(start, end, freq="D", inclusive="left")
    canonical = rc.crowd(0.75, profile)
    if not window.isin(canonical.index).all() or lab.grid[-1] < end:
        raise ValueError("canonical F1 does not cover the registered cashflow dates")

    allocation = pd.Series(evaluator.COIN_WEIGHT, index=base.index)
    books = {}
    for label, targets in (("base", base), ("add", added)):
        per_coin = {}
        for symbol in ca.REF:
            f = lab.fr[symbol]
            net, exposure, turnover, components = ce.coin_book(f, targets[symbol], allocation, "maker",
                                                                lab.wins[symbol], components=True)
            daily = components.drop(columns="held_weight").groupby(components.index.floor("D")).sum()
            daily["net"], daily["exposure"], daily["turnover"] = net, exposure, turnover
            np.testing.assert_allclose(daily["gross_price_pnl"] + daily["funding_pnl"] - daily["fee"] -
                                       daily["slippage"], net, rtol=0, atol=1e-12)
            per_coin[symbol] = daily
        books[label] = per_coin
    unfiltered = pd.concat([books["base"][s]["net"].loc[canonical.index] for s in ca.REF], axis=1).sum(axis=1)
    np.testing.assert_array_equal(unfiltered.to_numpy(), canonical.to_numpy(), err_msg="canonical F1 parity")
    totals = {label: sum(book[s].loc[window] for s in ca.REF) for label, book in books.items()}
    x, y = totals["base"]["net"], totals["add"]["net"]
    gains = evaluator.overlay_paired_gain(x, y)
    by_period = {}
    for name, lower, upper in rc.PERIODS:
        mask = (x.index >= lower) & (x.index < upper)
        by_period[name] = dict(net_gain_pct_points=float((y[mask] - x[mask]).sum() * 100),
                               sharpe_gain=float(rc.sharpe(y[mask]) - rc.sharpe(x[mask])))

    fit = x.index < seen_start
    target_vol = min(x[fit].std(), y[fit].std())
    sx, sy = float(target_vol / x[fit].std()), float(target_vol / y[fit].std())
    risk_x, risk_y = x[~fit] * sx, y[~fit] * sy
    risk_match = dict(base_scale=sx, add_scale=sy, calibration="selection only, daily stdev, no scaling above 1",
                      seen_test=evaluator.overlay_paired_gain(risk_x, risk_y),
                      base_seen_test=rc.perf(risk_x), add_seen_test=rc.perf(risk_y),
                      realized_base_vol_pct=float(risk_x.std() * np.sqrt(365) * 100),
                      realized_add_vol_pct=float(risk_y.std() * np.sqrt(365) * 100))
    passed = (all(g["gain"] > 0 and g["p_gain_le_0"] <= 0.10 for g in gains.values()) and
              all(min(by_period[p].values()) >= 0 for p in ("half1", "half2", "test")) and
              risk_match["seen_test"]["net_pct_points"]["gain"] > 0)

    nonzero = extra.loc[window].ne(0)
    ep_rows = []
    for symbol in ca.REF:
        for t in window[nonzero[symbol]]:
            ep_rows.append(dict(coin=symbol, start=t.isoformat(), end=(t + pd.Timedelta(days=1)).isoformat(),
                                verdict="accepted", side=int(np.sign(extra.at[t, symbol])),
                                additional_fraction=float(extra.at[t, symbol] * evaluator.COIN_WEIGHT)))
    status = "PASS" if passed else "FAIL"
    reason = ("Tek ek giriş kuralı kayıtlı ölçütleri karşıladı." if passed else
              "Tek ek giriş kuralı kayıtlı ölçütleri karşılamadı.")
    cash_delta = (totals["add"] - totals["base"]).sum()

    def card(net, label):
        return {**rc.perf(net), "cagr_pct": float(((1 + net).prod() ** (365 / len(net)) - 1) * 100),
                "net_arithmetic_pct": float(net.sum() * 100),
                "avg_gross_exposure_pct": float(totals[label]["exposure"].mean() * 100)}

    comparison = dict(rule=RULE, costs=costs, baseline_exact_parity=True,
                      first_day=start.isoformat(), end_exclusive=end.isoformat(),
                      eligible=int(eligible.loc[window].sum().sum()), executed=int(nonzero.sum().sum()),
                      capacity_blocked=int((eligible.loc[window] & ~nonzero).sum().sum()),
                      capacity_clipped=int((nonzero & extra.loc[window].abs().lt(base.loc[window].abs() * 0.5)).sum().sum()),
                      base=card(x, "base"), add=card(y, "add"), paired=gains, period_gain=by_period,
                      cashflow_delta_pct_points={k: float(cash_delta[k] * 100) for k in
                                                 ("gross_price_pnl", "funding_pnl", "fee", "slippage", "net")},
                      risk_match=risk_match, portfolio_contribution=rc.contribution(y, rc.sleeves(profile).loc[window]))
    ledger = dict(additions=ep_rows, cashflows={label: {s: df.loc[window].reset_index(names="date")
                  .assign(date=lambda t: t["date"].astype(str)).to_dict("records") for s, df in b.items()}
                  for label, b in books.items()})
    metrics = {name: evaluator._overlay_window(y, ep_rows, low, end) for name, low in
               (("evaluation", start), ("holdout", seen_start), ("recent_120d", end - pd.Timedelta(days=120)))}
    return dict(status=status, reason=reason, comparison=comparison, ledger=ledger, metrics=metrics)


def run(plan_path, registration_path, out):
    plan_path, registration_path, out = [_within(ROOT, path) for path in (plan_path, registration_path, out)]
    committed = subprocess.check_output(["git", "show", f"HEAD:{plan_path.relative_to(ROOT).as_posix()}"], cwd=ROOT)
    reg = gov.registration(ROOT, registration_path)
    plan = reg["plan"]
    if plan_path.read_bytes() != committed or json.loads(committed) != plan:
        raise ValueError("daily add plan must match committed and registered bytes")
    spec, = plan["trial_specs"]
    if (plan["candidate_id"] != CANDIDATE or plan["candidate_family"] != "CROWD_F1"
            or plan["execution"]["adapter"] != ADAPTER or spec["trial_id"] != TRIAL
            or spec["parameters"] != RULE or plan["execution"]["return_basis"] != BASIS
            or not plan["split"]["holdout_previously_seen"]):
        raise ValueError("wrong registered F1 add rule")
    with trial_dispatch_lock(ROOT, reg, TRIAL):
        out.mkdir(parents=True, exist_ok=False)
        receipt = claim_trial(ROOT, reg, TRIAL, strategy_identity_hash=plan["strategy_identity"]["identity_hash"],
                              parameter_hash=spec["trial_config_hash"], candidate_family=plan["candidate_family"],
                              evaluated_periods=plan["evaluated_periods"])
        started = _now()
        try:
            value = evaluate(plan)
            json.dumps(value, allow_nan=False)
            finished = _now()
        except Exception as exc:
            value = dict(status="ERROR", reason=f"{type(exc).__name__}: {exc}", comparison={}, ledger={},
                         metrics={k: _zero_metrics() for k in ("evaluation", "holdout", "recent_120d")})
            finished = None
        _json(out / "comparison.json", value["comparison"])
        _json(out / "daily_ledger.json", value["ledger"])
        _json(out / "environment.json", dict(python=sys.version, pandas=pd.__version__, numpy=np.__version__,
                                             plan_inputs=plan["inputs"]))
        artifacts = {k: _ref(ROOT, out / path) for k, path in (("ledger", "daily_ledger.json"),
                     ("baseline_comparison", "comparison.json"), ("environment", "environment.json"))}
        trial_result = dict(artifact_kind="trial_result", trial_id=TRIAL, receipt_hash=receipt["receipt_hash"],
                            parameter_hash=receipt["parameter_hash"], status=value["status"], reason=value["reason"],
                            started_at=started, finished_at=finished, train_score=None, score_window="train_only")
        if finished:
            observations = dict(artifact_kind="train_observations", trial_id=TRIAL, receipt_hash=receipt["receipt_hash"],
                                strategy_identity_hash=receipt["strategy_identity_hash"], score_formula="sum_net_bps",
                                window_start=plan["scope"]["start"], window_end=plan["split"]["train_end"], rows=[])
            _json(out / "train_observations.json", observations)
            trial_result.update(train_score=0.0, ledger_artifact=artifacts["ledger"],
                                train_observations_artifact=_ref(ROOT, out / "train_observations.json"))
        _json(out / "trial_result.json", trial_result)
        result_ref = _ref(ROOT, out / "trial_result.json")
        record_trial_outcome(ROOT, reg, receipt, result_ref)
        c = value["comparison"]
        _append_ledger(ROOT / evaluator.LEDGER.relative_to(ROOT), dict(
            at=_now(), name=CANDIDATE, family=plan["candidate_family"], source="CROWD_F1",
            plan=plan_path.relative_to(ROOT).as_posix(), experiment_id=plan["experiment_id"],
            code_sha=gov.file_hash(Path(__file__)), receipt_hash=receipt["receipt_hash"],
            trades=c.get("executed"), sharpe=c.get("add", {}).get("sharpe"),
            p=c.get("paired", {}).get("sharpe", {}).get("p_gain_le_0"),
            status=value["status"], reason=value["reason"]))
        seal = seal_trial_receipts(ROOT, reg)
        lines = ["# F1 ikinci gün ek giriş", "", f"{value['status']}. {value['reason']}", ""]
        if finished:
            lines += [f"Dönem {c['first_day'][:10]}–{c['end_exclusive'][:10]} (bitiş hariç, görülmüş veri).",
                      f"{c['eligible']} uygun fırsat, {c['executed']} ek emir; {c['capacity_blocked']} tavan nedeniyle elendi.",
                      f"F1 / ek giriş yıllık bileşik %{c['base']['cagr_pct']:.2f} / %{c['add']['cagr_pct']:.2f}; "
                      f"Sharpe {c['base']['sharpe']:.2f} / {c['add']['sharpe']:.2f}.",
                      f"Eşli aritmetik net fark {c['paired']['net_pct_points']['gain']:+.2f} puan; "
                      f"seçim oynaklığıyla eşitlenen görülmüş test farkı "
                      f"{c['risk_match']['seen_test']['net_pct_points']['gain']:+.2f} puan.", ""]
        lines += ["Günlük net sabit referans portföy nominaline göredir. Bilimsel kapılar NOT_VALIDATED.", "",
                  "[Karşılaştırma](comparison.json) · [Defter](daily_ledger.json) · "
                  "[Deneme](trial_result.json) · [JSON raporu](research_report.json) · [Sözleşme](gate_audit.json)", ""]
        with (out / "report.md").open("x", encoding="utf-8", newline="\n") as stream:
            stream.write("\n".join(lines))
        artifacts["human_report"] = _ref(ROOT, out / "report.md")
        trial = {k: trial_result[k] for k in ("trial_id", "status", "reason", "started_at", "finished_at", "train_score")}
        trial.update(receipt=receipt, artifact=result_ref)
        if finished:
            trial["train_observations_artifact"] = trial_result["train_observations_artifact"]
        report = dict(schema_version="research_report_v2", experiment_id=plan["experiment_id"],
                      candidate_id=CANDIDATE, candidate_version=plan["candidate_version"],
                      candidate_family=plan["candidate_family"], evaluated_periods=plan["evaluated_periods"],
                      registration=_ref(ROOT, registration_path), trial_execution_seal_hash=seal["seal_hash"],
                      strategy_identity_hash=receipt["strategy_identity_hash"], started_at=started, finished_at=_now(),
                      training_pnl_included_in_headline=False, ledger_dimensions=dict(scenario_id=TRIAL, engine=ADAPTER),
                      selected_trial_id=TRIAL if finished else None, trials=[trial], artifacts=artifacts,
                      metrics=value["metrics"], checks={k: dict(status="NOT_VALIDATED", reason="Paired daily diagnostic only.")
                                                       for k in gov.CHECKS}, conclusion=value["reason"])
        _json(out / "research_report.json", report)
        _json(out / "gate_audit.json", gov.validate_report(report, ROOT))
        print(value["status"], value["reason"], out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan")
    parser.add_argument("registration")
    parser.add_argument("out")
    args = parser.parse_args()
    run(args.plan, args.registration, args.out)
