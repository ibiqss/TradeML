"""Independent report arithmetic, never uses a producer's aggregate metrics.

Basis: unlevered entry-notional bps. Prices are reference fills BEFORE the
explicit nonnegative fee/slippage costs; funding_pnl_bps is signed cash flow.
Cohorts use signal_available_at; evaluation includes its holdout subset.
"""
from __future__ import annotations

import json
import io
import math
from datetime import datetime, timedelta
from pathlib import Path


def timestamp(value):
    stamp = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if stamp.tzinfo is None:
        raise ValueError("ledger timezone required")
    return stamp


def number(value):
    if type(value) not in (float, int) or not math.isfinite(value):
        raise ValueError("finite numeric ledger value required")
    return float(value)


def summarize(rows):
    # Events at identical availability times settle together, not in coin order.
    events = {}
    gains = losses = 0.0
    for row in rows:
        net = row["net_return_bps"]
        gains += max(net, 0.)
        losses += min(net, 0.)
        stamp = timestamp(row["outcome_available_at"])
        events[stamp] = events.get(stamp, 0.) + net
    equity = peak = dd = 0.0
    for stamp in sorted(events):
        equity += events[stamp]
        peak = max(peak, equity)
        dd = max(dd, peak - equity)
    return dict(return_basis="unlevered_fixed_notional_bps", trade_count=len(rows),
                net_bps=gains + losses, gross_winner_bps=gains, gross_loser_bps=losses,
                max_dd_bps=dd)


def reconcile_ledger(
    path: Path,
    plan: dict,
    reported: dict,
    dimensions: dict,
    *,
    verified_bytes: bytes | None = None,
):
    if not dimensions or set(dimensions) != {"scenario_id", "engine"} or not all(isinstance(v, str) and v for v in dimensions.values()):
        raise ValueError("explicit ledger scenario/engine dimensions required")
    if verified_bytes is not None and not isinstance(verified_bytes, bytes):
        raise ValueError("verified ledger content must be bytes")
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        import pandas as pd
        rows = (
            pd.read_parquet(io.BytesIO(verified_bytes)).to_dict("records")
            if verified_bytes is not None
            else pd.read_parquet(path).to_dict("records")
        )
    elif suffix == ".json":
        payload = (
            json.loads(verified_bytes.decode("utf-8"))
            if verified_bytes is not None
            else json.loads(path.read_text(encoding="utf-8"))
        )
        rows = payload.get("trades", payload.get("rows")) if isinstance(payload, dict) else payload
    else:
        raise ValueError("reconciliation needs JSON trades or parquet adapter")
    if not isinstance(rows, list):
        raise ValueError("explicit trade rows required")
    start, end = timestamp(plan["scope"]["start"]), timestamp(plan["scope"]["end"])
    train_end = timestamp(plan["split"]["train_end"])
    evaluation = timestamp(plan["split"]["evaluation_start"])
    holdout = timestamp(plan["split"]["holdout_start"])
    groups = {key: [] for key in ("train_diagnostic", "evaluation", "holdout", "recent_120d")}
    continuous = (plan.get("execution", {}).get("adapter") == "declarative_shared_engine_v1"
                  and plan["execution"].get("cohort_policy") == "continuous_wallet_signal_cohorts_v1")
    excluded_boundary_rows = 0
    ids = set()
    for row in rows:
        identity = row.get("trade_id")
        if not isinstance(identity, str) or not identity or identity in ids:
            raise ValueError("duplicate/missing ledger trade_id")
        ids.add(identity)
        for key in ("candidate_id", "candidate_version"):
            if row.get(key) != plan[key]:
                raise ValueError(f"ledger identity mismatch: {key}")
        if any(row.get(k) != v for k, v in dimensions.items()):
            raise ValueError("mixed ledger scenario/engine")
        declared_regimes = plan["scope"]["regimes"]
        regime = row.get("regime")
        regime_in_scope = regime in declared_regimes
        unresolved_mixed_regime = regime == "DECLARED_SCOPE_MIXED_UNATTRIBUTED" and len(declared_regimes) > 1
        if row.get("symbol") not in plan["scope"]["symbols"] or not (regime_in_scope or unresolved_mixed_regime) or row.get("timeframe") != plan["scope"]["timeframe"]:
            raise ValueError("ledger scope mismatch")
        signal, entry, outcome = (timestamp(row[k]) for k in ("signal_available_at", "entry_time", "outcome_available_at"))
        if not start <= signal <= entry <= outcome <= end or signal == end:
            raise ValueError("ledger availability/chronology outside scope")
        a, b = number(row["entry_price"]), number(row["exit_price"])
        if a <= 0 or b <= 0 or row.get("side") not in {"LONG", "SHORT"}:
            raise ValueError("invalid ledger price/side")
        gross = (1 if row["side"] == "LONG" else -1) * (b / a - 1.) * 10000
        fee, slip, funding = (number(row[k]) for k in ("fee_bps", "slippage_bps", "funding_pnl_bps"))
        if fee < 0 or slip < 0:
            raise ValueError("negative fee/slippage cost")
        net = gross - fee - slip + funding
        if not math.isclose(gross, number(row["gross_return_bps"]), abs_tol=1e-6, rel_tol=1e-10) or not math.isclose(net, number(row["net_return_bps"]), abs_tol=1e-6, rel_tol=1e-10):
            raise ValueError("ledger price/cost/net arithmetic mismatch")
        if signal < train_end:
            if outcome > train_end:
                if continuous:
                    excluded_boundary_rows += 1
                    continue
                raise ValueError("training outcome crosses split")
            groups["train_diagnostic"].append(row)
        elif signal < evaluation:
            if continuous:
                excluded_boundary_rows += 1
                continue
            raise ValueError("trade in purge/embargo gap")
        else:
            groups["evaluation"].append(row)
            if signal >= holdout:
                groups["holdout"].append(row)
            if signal >= end - timedelta(days=120):
                groups["recent_120d"].append(row)
    computed = {key: summarize(value) for key, value in groups.items()}
    for window, values in computed.items():
        for key, value in values.items():
            claimed = reported[window].get(key)
            if isinstance(value, str):
                equal = value == claimed
            else:
                equal = math.isclose(number(claimed), value, rel_tol=1e-10, abs_tol=1e-6)
            if not equal:
                raise ValueError(f"report/ledger metric mismatch: {window}.{key}")
    result = {"status": "PASS", "method": "independent_price_cost_window_recalculation_v1", "metrics": computed,
              "drawdown_basis": "simultaneous_realized_fixed_notional_bps_not_wallet_mtm", "row_count": len(rows)}
    if continuous:
        result.update(cohort_policy="continuous_wallet_signal_cohorts_v1", excluded_boundary_rows=excluded_boundary_rows)
    return result
