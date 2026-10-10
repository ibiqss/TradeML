"""Portfolio-level hypothesis statistics for one funded engine run.

Tests the combined portfolio as ONE preregistered hypothesis (M=1) instead of
each component separately, and reports what the combination is made of:
daily wallet returns, per-component contributions and the correlation of
component daily PnL. A diagnostic, not a gate: the 16 registered checks and
their evidence rules are unchanged.

Returns are realised-cash daily returns on equity (closed trades and funding
booked on their outcome/cash day); open MTM is excluded so every number traces
to the ledger. Unannualised daily statistics are reported alongside
annualised ones (sqrt(365), crypto trades every day).
"""
from __future__ import annotations

import math
from statistics import NormalDist

import pandas as pd

NORMAL = NormalDist()


def _owner(row):
    return row.get("component_id") or "__strategy__"


def daily_component_pnl(trades, *, start, end):
    """Closed net PnL (USDT) per UTC day and component, zero-filled."""
    days = pd.date_range(pd.Timestamp(start).tz_convert("UTC").floor("D"), pd.Timestamp(end).tz_convert("UTC").floor("D"), freq="D")
    owners = sorted({_owner(row) for row in trades}) or ["__strategy__"]
    table = pd.DataFrame(0.0, index=days, columns=owners)
    for row in trades:
        day = pd.Timestamp(row["outcome_available_at"]).tz_convert("UTC").floor("D")
        if day in table.index:
            table.loc[day, _owner(row)] += float(row["net_pnl_usdt"])
    return table


def portfolio_hypothesis(engine, *, initial_equity, start, end, min_days=30):
    trades = engine["trades"]
    pnl = daily_component_pnl(trades, start=start, end=end)
    total = pnl.sum(axis=1)
    equity = initial_equity + total.cumsum().shift(1, fill_value=0.0)
    returns = total / equity
    n = len(returns)
    out = dict(schema_version="portfolio_hypothesis_v1", hypotheses=1, days=n, trades=len(trades),
               components=list(pnl.columns), status="DIAGNOSTIC_NOT_GATE")
    contributions = {owner: float(pnl[owner].sum()) for owner in pnl.columns}
    out["component_net_pnl_usdt"] = contributions
    out["component_trades"] = {owner: sum(1 for row in trades if _owner(row) == owner) for owner in pnl.columns}
    active = pnl.loc[:, (pnl != 0).any()]
    out["component_daily_pnl_correlation"] = (
        {a: {b: (None if pd.isna(v) else float(v)) for b, v in row.items()} for a, row in active.corr().iterrows()}
        if active.shape[1] > 1 else {})
    if n < min_days or returns.std(ddof=1) == 0 or not math.isfinite(returns.std(ddof=1)):
        out.update(status="INSUFFICIENT_DATA", reason=f"needs >= {min_days} days with non-constant returns")
        return out
    mean, sd = float(returns.mean()), float(returns.std(ddof=1))
    sharpe = mean / sd
    centered = returns - mean
    m2 = float((centered ** 2).mean())
    skew = float((centered ** 3).mean()) / m2 ** 1.5
    kurt = float((centered ** 4).mean()) / m2 ** 2
    denominator = 1 - skew * sharpe + (kurt - 1) * sharpe ** 2 / 4
    psr = NORMAL.cdf(sharpe * math.sqrt(n - 1) / math.sqrt(denominator)) if denominator > 0 else None
    t_stat = sharpe * math.sqrt(n)
    out.update(net_pnl_usdt=float(total.sum()), total_return=float(total.sum() / initial_equity),
               daily_mean_return=mean, daily_std_return=sd, daily_sharpe=sharpe,
               annualized_sharpe=sharpe * math.sqrt(365), t_stat=t_stat,
               one_sided_p_value=1 - NORMAL.cdf(t_stat), probabilistic_sharpe=psr,
               skewness=skew, raw_kurtosis=kurt,
               max_drawdown_usdt=float((equity + total - (equity + total).cummax()).min()),
               limitation="Daily realised-cash returns; serial dependence and open MTM are not modelled. "
                          "Diagnostic only: it does not replace the registered walk-forward/MC/independent gates.")
    return out


# ---- preregistered daily mark-to-market portfolio test ---------------------

PREREGISTRATION_SCHEMA = "portfolio_daily_mtm_hypothesis_v1"
EVIDENCE_SCHEMA = "portfolio_daily_mtm_evidence_v1"
SOURCE = "research/validation/portfolio_hypothesis.py"
PREREGISTRATION_FIELDS = {"schema_version", "periods", "alpha", "min_days", "decision_rule"}
DECISION_RULE = "one_sided_daily_mtm_t_at_or_above_normal_critical_value"
# Beta-adjusted: the intercept of daily wallet returns on the equal-weight market of the
# registered symbols must clear the critical t, so a long book cannot pass on beta alone.
ALPHA_RULE = "one_sided_daily_mtm_alpha_t_vs_equal_weight_market"
DECISION_RULES = {DECISION_RULE, ALPHA_RULE}


def _utc_day(value, label):
    stamp = pd.Timestamp(value)
    if pd.isna(stamp) or stamp.tzinfo is None or stamp.utcoffset().total_seconds() != 0 or stamp != stamp.floor("D"):
        raise ValueError(f"{label}: explicit UTC day boundary required")
    return stamp


def validate_preregistration(spec):
    """The blueprint's ``portfolio_hypothesis`` block: periods and rule, fixed before any claim."""
    if not isinstance(spec, dict) or set(spec) != PREREGISTRATION_FIELDS or spec["schema_version"] != PREREGISTRATION_SCHEMA:
        raise ValueError("CAPABILITY_REQUIRED: exact portfolio_daily_mtm_hypothesis_v1 preregistration required")
    if spec["decision_rule"] not in DECISION_RULES:
        raise ValueError("unsupported portfolio decision rule")
    alpha = spec["alpha"]
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not 0 < alpha < .5:
        raise ValueError("portfolio alpha must be in (0, 0.5)")
    if type(spec["min_days"]) is not int or spec["min_days"] < 2:
        raise ValueError("portfolio test needs a preregistered minimum day count")
    periods = spec["periods"]
    if not isinstance(periods, list) or not periods:
        raise ValueError("portfolio test needs preregistered periods")
    ids, previous_end = set(), None
    for period in periods:
        if not isinstance(period, dict) or set(period) != {"period_id", "start", "end", "previously_seen"}:
            raise ValueError("portfolio period requires period_id/start/end/previously_seen")
        if not isinstance(period["period_id"], str) or not period["period_id"] or period["period_id"] in ids:
            raise ValueError("unique portfolio period IDs required")
        ids.add(period["period_id"])
        start, end = _utc_day(period["start"], "period start"), _utc_day(period["end"], "period end")
        if not start < end or (previous_end is not None and start < previous_end):
            raise ValueError("portfolio periods must be ordered and non-overlapping")
        if type(period["previously_seen"]) is not bool:
            raise ValueError("previously_seen must be explicit")
        previous_end = end
    return spec


def daily_mtm_returns(timeline, periods):
    """Close-to-close returns of each UTC day's last hourly MTM equity.

    The equity stamped at T is the wallet after the bar closing at T, so
    T == 00:00 closes the previous day. Day d belongs to a period when
    start <= d < end; its return uses the previous day's closing equity.
    """
    if not timeline:
        raise ValueError("wallet timeline required")
    stamps = pd.to_datetime([row["time"] for row in timeline], utc=True)
    equity = pd.Series([float(row["equity_usdt"]) for row in timeline], index=stamps).sort_index()
    if not equity.index.is_unique or not equity.map(math.isfinite).all() or (equity <= 0).any():
        raise ValueError("wallet timeline must be unique, finite and solvent")
    daily = equity.groupby((equity.index - pd.Timedelta(1, unit="ns")).floor("D")).last()
    returns = daily / daily.shift(1) - 1
    return [returns[(returns.index >= pd.Timestamp(p["start"])) & (returns.index < pd.Timestamp(p["end"]))].dropna().rename(p["period_id"])
            for p in periods]


def daily_market_returns(frames):
    """Equal-weight close-to-close return of the registered symbols per UTC day.

    ``frames`` maps symbol -> hourly OHLC indexed by bar open; the bar opening
    at 23:00 closes the day, matching the wallet's day convention.
    """
    closes = {}
    for symbol, frame in frames.items():
        close = frame["close"].astype(float)
        closes[symbol] = close.groupby((close.index + pd.Timedelta(hours=1) - pd.Timedelta(1, unit="ns")).floor("D")).last()
    table = pd.DataFrame(closes).sort_index()
    return (table / table.shift(1) - 1).mean(axis=1, skipna=False).dropna()


def _alpha_stats(returns, market):
    joined = pd.concat([returns.rename("wallet"), market.rename("market")], axis=1, join="inner").dropna()
    n = len(joined)
    if n < 3 or joined["market"].std(ddof=1) == 0:
        return dict(days=n, status="INSUFFICIENT_DATA")
    x, y = joined["market"].to_numpy(), joined["wallet"].to_numpy()
    xm, ym = x.mean(), y.mean()
    beta = float(((x - xm) * (y - ym)).sum() / ((x - xm) ** 2).sum())
    intercept = float(ym - beta * xm)
    residual = y - intercept - beta * x
    sigma2 = float((residual ** 2).sum() / (n - 2))
    se = math.sqrt(sigma2 * (1 / n + xm ** 2 / ((x - xm) ** 2).sum()))
    t_alpha = intercept / se if se > 0 else 0.0
    return dict(days=n, alpha_daily=intercept, alpha_annualized=intercept * 365, beta=beta, alpha_t=t_alpha,
                one_sided_p_value=1 - NORMAL.cdf(t_alpha), residual_daily_std=math.sqrt(sigma2),
                information_ratio_annualized=intercept / math.sqrt(sigma2) * math.sqrt(365) if sigma2 > 0 else None)


def _stats(returns):
    n = len(returns)
    if n < 2 or not math.isfinite(returns.std(ddof=1)) or returns.std(ddof=1) == 0:
        return dict(days=n, status="INSUFFICIENT_DATA")
    mean, sd = float(returns.mean()), float(returns.std(ddof=1))
    sharpe = mean / sd
    centered = returns - mean
    m2 = float((centered ** 2).mean())
    skew = float((centered ** 3).mean()) / m2 ** 1.5
    kurt = float((centered ** 4).mean()) / m2 ** 2
    denominator = 1 - skew * sharpe + (kurt - 1) * sharpe ** 2 / 4
    t_stat = sharpe * math.sqrt(n)
    curve = (1 + returns).cumprod()
    return dict(days=n, daily_mean_return=mean, daily_std_return=sd, daily_sharpe=sharpe,
                annualized_sharpe=sharpe * math.sqrt(365), t_stat=t_stat, one_sided_p_value=1 - NORMAL.cdf(t_stat),
                probabilistic_sharpe=NORMAL.cdf(sharpe * math.sqrt(n - 1) / math.sqrt(denominator)) if denominator > 0 else None,
                compounded_return=float(curve.iloc[-1] - 1), max_drawdown=float((curve / curve.cummax() - 1).min()),
                skewness=skew, raw_kurtosis=kurt)


def mtm_hypothesis(engine, spec, market=None):
    """One pooled test over every preregistered period, plus per-period and component detail."""
    validate_preregistration(spec)
    beta_adjusted = spec["decision_rule"] == ALPHA_RULE
    if beta_adjusted and market is None:
        raise ValueError("the beta-adjusted rule needs the registered market returns")
    pieces = daily_mtm_returns(engine["wallet_timeline"], spec["periods"])
    pooled = pd.concat(pieces)
    critical = NORMAL.inv_cdf(1 - spec["alpha"])
    result = dict(schema_version=EVIDENCE_SCHEMA, hypotheses=1, decision_rule=spec["decision_rule"], alpha=spec["alpha"],
                  critical_t=critical, pooled=_stats(pooled),
                  periods={p["period_id"]: dict(_stats(piece), previously_seen=p["previously_seen"], start=p["start"], end=p["end"])
                           for p, piece in zip(spec["periods"], pieces)})
    if market is not None:
        result["pooled_alpha"] = _alpha_stats(pooled, market)
        for p, piece in zip(spec["periods"], pieces):
            result["periods"][p["period_id"]]["alpha"] = _alpha_stats(piece, market)
    statistic = result["pooled_alpha"] if beta_adjusted else result["pooled"]
    if statistic.get("status") == "INSUFFICIENT_DATA" or len(pooled) < spec["min_days"]:
        result.update(status="INSUFFICIENT_DATA", reason=f"needs >= {spec['min_days']} preregistered days with varying returns")
    else:
        result["status"] = "SUPPORTED" if statistic["alpha_t" if beta_adjusted else "t_stat"] >= critical else "NOT_SUPPORTED"
    inside = lambda row: any(pd.Timestamp(p["start"]) <= pd.Timestamp(row["outcome_available_at"]) < pd.Timestamp(p["end"])
                             for p in spec["periods"])
    trades = [row for row in engine["trades"] if inside(row)]
    owners = sorted({_owner(r) for r in trades})
    days = pd.DatetimeIndex(pooled.index)
    table = daily_component_pnl(trades, start=days.min(), end=days.max()) if len(days) else pd.DataFrame()
    table = table.loc[table.index.isin(days)]
    active = table.loc[:, (table != 0).any()] if not table.empty else table
    result["component_attribution"] = dict(
        basis="closed trades whose outcome is available inside a preregistered period (realised, not MTM)",
        net_pnl_usdt={o: float(sum(r["net_pnl_usdt"] for r in trades if _owner(r) == o)) for o in owners},
        trades={o: sum(1 for r in trades if _owner(r) == o) for o in owners},
        daily_pnl_correlation=({a: {b: (None if pd.isna(v) else float(v)) for b, v in row.items()} for a, row in active.corr().iterrows()}
                               if active.shape[1] > 1 else {}))
    result.update(scientific_status="NOT_VALIDATED", shadow_allowed=False, live_allowed=False,
                  limitation="Daily MTM t-test treats days as independent; trend books are serially dependent. "
                             "It is the preregistered M=1 portfolio question, not a replacement for the 16 registered gates.")
    return result


def publish(root, parent_ref):
    """Compute the blueprint-preregistered portfolio test for a sealed report's selected raw run."""
    from pathlib import Path
    from analysis.strategy_factory import research_governance as gov
    from analysis.strategy_factory import registered_trial_runner as runner
    from analysis.strategy_factory.registered_trial_reporting import _publish_text
    root = Path(root).resolve(strict=True)
    parent = gov._read_verified_json(root, parent_ref)
    validation = gov.validate_report(parent, root)
    registered = runner._canonical_registration(root, parent["registration"])
    plan = registered["plan"]
    if not any(ref.get("role") == "code" and ref["path"] == SOURCE and ref["sha256"] == gov.file_hash(root / SOURCE) for ref in plan["inputs"]):
        raise ValueError("CAPABILITY_REQUIRED: portfolio test source must be registered and unchanged")
    blueprint = gov._read_verified_json(root, plan["blueprint"])
    spec = validate_preregistration(blueprint.get("portfolio_hypothesis"))
    winner = next((t for t in parent["trials"] if t["trial_id"] == validation["selected_trial_id"]), None)
    if winner is None:
        raise ValueError("portfolio test requires an authentic selected trial")
    result = gov._read_verified_json(root, winner["artifact"])
    gov.validate_registered_trial_result(root, result, winner["receipt"], plan)
    engine = gov._read_verified_json(root, result["execution_artifacts"]["execution"])["economic_engine_result"]
    if any(engine["unfinished"].values()):
        raise ValueError("NON_COMPARABLE: an unfinished lifecycle cannot enter the portfolio test")
    market = None
    if spec["decision_rule"] == ALPHA_RULE:
        frames = {}
        for ref in plan["inputs"]:
            if ref.get("input_kind") == "ohlcv_1h" and ref.get("symbol") in plan["scope"]["symbols"]:
                gov.reference(root, ref)  # hash-verified registered source
                table = pd.read_parquet(root / ref["path"])
                stamps = pd.to_datetime(table["timestamp"], utc=True)
                frames[ref["symbol"]] = table.set_index(stamps).sort_index()[["close"]]
        if set(frames) != set(plan["scope"]["symbols"]):
            raise ValueError("beta-adjusted rule needs one registered hourly OHLCV input per scope symbol")
        market = daily_market_returns(frames)
    evidence = dict(mtm_hypothesis(engine, spec, market), candidate_id=plan["candidate_id"], candidate_version=plan["candidate_version"],
                    registration_hash=registered["registration_hash"], strategy_identity_hash=plan["strategy_identity"]["identity_hash"],
                    selected_trial_id=winner["trial_id"], selected_result_sha256=winner["artifact"]["sha256"],
                    source_report=parent_ref, preregistration=dict(blueprint=plan["blueprint"], spec_hash=gov.digest(spec)))
    base = (Path("analysis/research_protocol/reports_v2") / plan["experiment_id"] / parent["trial_execution_seal_hash"]
            / EVIDENCE_SCHEMA / gov.digest(dict(parent=parent_ref)))
    ref = runner._publish_json_artifact(root, (base / "portfolio_hypothesis.json").as_posix(), evidence)
    lines = [f"# {plan['candidate_id']} — preregistered portfolio test", "",
             f"Status **{evidence['status']}** (one-sided, alpha {spec['alpha']}, critical t {evidence['critical_t']:.3f}).", "",
             "| Period | Seen before | Days | Annual Sharpe | t | Return | Max DD |", "|---|---|---:|---:|---:|---:|---:|"]
    for pid, stats in [*evidence["periods"].items(), ("POOLED", dict(evidence["pooled"], previously_seen="mixed"))]:
        if stats.get("status") == "INSUFFICIENT_DATA":
            lines.append(f"| {pid} | {stats['previously_seen']} | {stats['days']} | — | — | — | — |")
        else:
            lines.append(f"| {pid} | {stats['previously_seen']} | {stats['days']} | {stats['annualized_sharpe']:.2f} | {stats['t_stat']:.2f} | "
                         f"{100 * stats['compounded_return']:.1f}% | {100 * stats['max_drawdown']:.1f}% |")
    if "pooled_alpha" in evidence and evidence["pooled_alpha"].get("status") != "INSUFFICIENT_DATA":
        a = evidence["pooled_alpha"]
        lines += ["", f"Beta-adjusted (equal-weight market): alpha {100 * a['alpha_annualized']:.1f}%/yr, beta {a['beta']:.3f}, "
                      f"alpha t {a['alpha_t']:.2f}, information ratio {a['information_ratio_annualized']:.2f}."]
    attribution = evidence["component_attribution"]["net_pnl_usdt"]
    lines += ["", "Component attribution (realised): " + ", ".join(f"{k} {v:.1f} USDT" for k, v in attribution.items()),
              "", evidence["limitation"], f"Source report: {parent_ref['path']}", f"Evidence: {ref['path']}", ""]
    summary = _publish_text(root, (base / "portfolio_hypothesis.md").as_posix(), "\n".join(lines))
    return dict(status=evidence["status"], evidence_artifact=ref, summary_artifact=summary)


if __name__ == "__main__":
    import json
    import sys
    from pathlib import Path
    request = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    if not isinstance(request, dict) or set(request) != {"source_report"}:
        raise SystemExit("request requires exactly source_report={path,sha256}")
    print(json.dumps(publish(Path(__file__).resolve().parents[2], request["source_report"]), indent=2))
