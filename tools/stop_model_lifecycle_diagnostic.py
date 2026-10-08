"""Full-lifecycle stop-model comparison for registered rule trials.

DIAGNOSTIC / NON_COMPARABLE: not a registered trial, claim, report or PASS.
Historical 5m MARK candles are not available locally, so runs B and C both use
TRADED OHLC as the mark proxy (hourly and 5m). Their difference isolates the
stop fill model with every other lifecycle effect (slots, funding, halts,
subsequent entries) re-executed by the same funded engine:

  A  registered profile, registered hourly marks (must reproduce the ledger)
  B  hourly adverse-extreme stop, traded OHLC as mark proxy
  C  5m first-crossing stop, traded OHLC as mark proxy (hourly and 5m)

Usage: python tools/stop_model_lifecycle_diagnostic.py OUT_DIR EXPERIMENT_ID [...]
"""
from __future__ import annotations

import copy
import json
import math
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from analysis.strategy_factory import research_governance as gov  # noqa: E402
from research.execution.registered_inputs import verify_registered_inputs  # noqa: E402
from research.execution.rule_execution import prepare, run_raw, study_signal_end  # noqa: E402
from research.execution.subbar_stops import MODEL  # noqa: E402

OHLC = ["open", "high", "low", "close"]
_FIVE = {}


def five_minute(symbol):
    if symbol not in _FIVE:
        table = pd.read_parquet(ROOT / f"data/historical/{symbol}USDT_5m.parquet")
        table["timestamp"] = pd.to_datetime(table["timestamp"], utc=True)
        _FIVE[symbol] = table.set_index("timestamp")[OHLC].sort_index().astype(float)
    return _FIVE[symbol]


def metrics(trades, split):
    train_end = pd.Timestamp(split["train_end"])
    evaluation = pd.Timestamp(split["evaluation_start"])
    holdout = pd.Timestamp(split["holdout_start"])
    periods = {"train": [], "evaluation": [], "holdout": []}
    for row in trades:
        signal = pd.Timestamp(row["signal_time"])
        if signal < train_end:
            periods["train"].append(row)
        elif signal >= evaluation:
            periods["evaluation"].append(row)
            if signal >= holdout:
                periods["holdout"].append(row)
    out = {}
    for name, rows in periods.items():
        net = [r["net_return_bps"] for r in rows]
        wins, losses = sum(v for v in net if v > 0), -sum(v for v in net if v < 0)
        out[name] = dict(trades=len(rows), net_bps=math.fsum(net),
                         gross_bps=math.fsum(r["gross_return_bps"] for r in rows),
                         net_pf=wins / losses if losses > 0 else None,
                         stops=sum(r["exit_reason"] == "PROTECTIVE_MARK_STOP" for r in rows))
    return out


def run(experiment_id):
    path = ROOT / "analysis/research_protocol/registrations" / experiment_id / "registration.json"
    # gov.registration() re-validates registered CODE pins too; read the plan
    # directly and authenticate its non-code inputs below instead.
    plan = json.loads(path.read_text(encoding="utf-8"))["plan"]
    spec = plan["trial_specs"][0]
    # Data/execution inputs stay hash-verified; registered CODE pins are
    # intentionally not enforced because this diagnostic runs the CURRENT engine.
    inputs = verify_registered_inputs(ROOT, [ref for ref in plan["inputs"] if ref.get("role") != "code"])
    program, raw, clocks, marks, events, rules, _ = prepare(plan, inputs)
    profile = spec["parameters"]["economic_profile"]
    policy = plan["execution"].get("portfolio_wallet_policy")
    signal_end = study_signal_end(plan)

    def engine(marks_used, profile_used, rules_used):
        # execution_frames() copies its frames; raw (with large context attrs)
        # is read-only here, so it is shared rather than deep-copied per run.
        result, _, _ = run_raw(program, raw, clocks, marks_used, copy.deepcopy(events),
                               profile_used, rules_used, signal_end=signal_end, portfolio_wallet_policy=policy)
        return result["trades"]

    proxy = {s: raw[s].loc[marks[s].index, OHLC].astype(float) for s in marks}
    pairs = {}
    for symbol, hourly in proxy.items():
        table = five_minute(symbol).loc[hourly.index[0]: hourly.index[-1] + pd.Timedelta(minutes=55)]
        pairs[symbol] = {"trade": table.copy(), "mark": table.copy()}
    subbar_profile = dict(copy.deepcopy(profile), stop_fill_model=MODEL)

    started = time.time()
    a = engine(marks, profile, rules)
    b = engine(proxy, profile, rules)
    c = engine(proxy, subbar_profile, dict(filters=rules, stop_subbars=pairs))
    return dict(experiment_id=experiment_id, candidate_id=plan["strategy_identity"]["candidate_id"],
                profile_schema=profile["schema_version"], seconds=round(time.time() - started, 1),
                A_registered=metrics(a, plan["split"]), B_hourly_proxy=metrics(b, plan["split"]),
                C_5m_proxy=metrics(c, plan["split"]))


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for experiment_id in sys.argv[2:]:
        target = out / f"{experiment_id}.json"
        if target.exists():
            continue
        try:
            payload = dict(status="COMPLETED", **run(experiment_id))
        except Exception as exc:  # recorded, never silently dropped
            payload = dict(status="ERROR", experiment_id=experiment_id, reason=f"{type(exc).__name__}: {exc}")
        payload["diagnostic_status"] = "NON_COMPARABLE_DIAGNOSTIC_TRADE_PRICE_AS_MARK_PROXY"
        target.write_text(json.dumps(payload, indent=1), encoding="utf-8")
        print(experiment_id, payload["status"], payload.get("seconds"), payload.get("reason", ""), flush=True)


if __name__ == "__main__":
    main()
