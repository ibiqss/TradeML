"""DIAGNOSTIC re-measurement of every registered declarative rule experiment on the CURRENT engine.

Not a registered run: nothing under analysis/research_protocol is written, no claim/receipt/report is
created and registered results stay authoritative. For each registration it replays the raw run
(a) with the registered profile on today's engine and (b) with the stop model switched to the paired
delayed 5m mark/trade model (registered snapshot 5m tables; skipped when they contradict the
registration's hourly OHLC). Output: one JSON line per experiment, resumable.

usage: python tools/replay_registered_rules.py OUT.jsonl [--workers N] [--only PREFIX ...]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SNAP = ROOT / "data/snapshots/refresh_20261008"


def _windows(plan):
    import pandas as pd
    split = plan["split"]
    return dict(train=(pd.Timestamp(plan["scope"]["start"]), pd.Timestamp(split["train_end"])),
                evaluation=(pd.Timestamp(split["evaluation_start"]), pd.Timestamp(split["holdout_start"])),
                holdout=(pd.Timestamp(split["holdout_start"]), pd.Timestamp(plan["scope"]["end"])))


def _metrics(engine, plan):
    import pandas as pd
    trades = engine["trades"]
    out = dict(trades=len(trades), net_usdt=round(sum(t["net_pnl_usdt"] for t in trades), 4),
               final_equity_usdt=round(engine["final_equity_usdt"], 4),
               max_dd_pct=round(max(r["drawdown_pct"] for r in engine["wallet_timeline"]), 3),
               stop_exits=sum(t.get("exit_reason") == "PROTECTIVE_MARK_STOP" for t in trades))
    wins = sum(t["net_return_bps"] for t in trades if t["net_return_bps"] > 0)
    losses = -sum(t["net_return_bps"] for t in trades if t["net_return_bps"] < 0)
    out["pf"] = round(wins / losses, 4) if losses > 0 else None
    out["mean_net_bps"] = round(sum(t["net_return_bps"] for t in trades) / len(trades), 3) if trades else None
    for name, (left, right) in _windows(plan).items():
        rows = [t for t in trades if left <= pd.Timestamp(t.get("signal_available_at") or t["entry_time"]) < right]
        out[name] = dict(trades=len(rows), net_bps=round(sum(t["net_return_bps"] for t in rows), 2),
                         net_usdt=round(sum(t["net_pnl_usdt"] for t in rows), 4))
    return out


def _subbars(raw):
    import pandas as pd
    pairs = {}
    for symbol, frame in raw.items():
        start, end = frame.index[0], frame.index[-1] + pd.Timedelta(minutes=55)
        pair = {}
        for label, path, column in (("trade", SNAP / f"historical/{symbol}USDT_5m.parquet", "timestamp"),
                                    ("mark", SNAP / f"futures_context/{symbol}USDT_mark_price_5m.parquet", "timestamp")):
            table = pd.read_parquet(path)
            table.index = pd.to_datetime(table[column], utc=True)
            pair[label] = table.sort_index().loc[start:end, ["open", "high", "low", "close"]].astype(float)
        pairs[symbol] = pair
    return pairs


def _diagnostic_profile(profile):
    """The same economics as a v1/v2 diagnostic profile (release clock/hash fields dropped)."""
    import copy
    from research.execution.economic_backtrader import (PORTFOLIO_FIELDS, PORTFOLIO_PROFILE_SCHEMA, PROFILE_SCHEMA,
                                                        RELEASE_FIELDS, RELEASE_PROFILE_SCHEMA, RELEASE_PROFILE_SCHEMAS)
    value = copy.deepcopy(profile)
    if value["schema_version"] in RELEASE_PROFILE_SCHEMAS:
        portfolio = value["schema_version"] == RELEASE_PROFILE_SCHEMA
        value = {k: v for k, v in value.items() if k not in RELEASE_FIELDS and (portfolio or k not in PORTFOLIO_FIELDS)}
        value["schema_version"] = PORTFOLIO_PROFILE_SCHEMA if portfolio else PROFILE_SCHEMA
    return value


def _consistent_hours(raw, marks, pairs):
    """Copies whose hourly OHLC equals the 5m aggregate wherever the registered hour disagrees with it."""
    import numpy as np
    columns = ["open", "high", "low", "close"]
    out_raw, out_marks, replaced = {}, {}, {}
    for symbol in raw:
        frame, mark = raw[symbol].copy(), marks[symbol].copy()
        count = 0
        for label, target in (("trade", frame), ("mark", mark)):
            agg = pairs[symbol][label].resample("h").agg(dict(open="first", high="max", low="min", close="last")).reindex(target.index)
            a, b = agg[columns].to_numpy(dtype=float), target[columns].to_numpy(dtype=float)
            bad = ~np.isclose(a, b, rtol=1e-10, atol=1e-9).all(axis=1) & np.isfinite(a).all(axis=1)
            if bad.any():
                for column in columns:
                    values = target[column].to_numpy(dtype=float).copy()
                    values[bad] = agg[column].to_numpy(dtype=float)[bad]
                    target[column] = values
                count += int(bad.sum())
        out_raw[symbol], out_marks[symbol] = frame, mark
        replaced[symbol] = count
    return out_raw, out_marks, replaced


SNAPSHOT_DIRS = {"data/historical": "historical", "data/futures_context": "futures_context", "data/microstructure": "microstructure",
                 "data/microstructure_spot": "microstructure_spot", "data/spot_historical": "spot_historical",
                 "data/orderbook_context": "orderbook_context"}
SEEN_FROM = "2024-09-21T16:00:00+00:00"  # the window start of the 2026-10-06 registered rounds


def _rebased_plan(plan):
    """The registered plan's program/profile on the refreshed snapshot over the inputs' common coverage."""
    import copy
    import hashlib
    import pandas as pd
    value = copy.deepcopy(plan)
    starts, ends = [pd.Timestamp("2023-09-01T00:00:00+00:00")], [pd.Timestamp("2026-09-20T00:00:00+00:00")]
    for ref in value["inputs"]:
        if ref.get("role") not in ("data", "context") or not ref.get("path"):
            continue
        path = Path(ref["path"].replace("\\", "/"))
        parent = path.parent.as_posix()
        if ref.get("input_kind") == "funding":  # mark-filled settlements (the raw table has missing marks)
            target = SNAP / "derived" / f"{ref['symbol']}USDT_funding_mark_filled.parquet"
        elif parent.startswith("data/snapshots/refresh_20261008/"):
            target = ROOT / path
        elif parent in SNAPSHOT_DIRS:
            target = SNAP / SNAPSHOT_DIRS[parent] / path.name
        else:
            raise ValueError(f"no snapshot equivalent for {ref['path']}")
        if not target.exists():
            raise ValueError(f"snapshot file missing: {target.name}")
        ref["path"] = target.relative_to(ROOT).as_posix()
        ref["sha256"] = hashlib.sha256(target.read_bytes()).hexdigest()
        if ref.get("input_kind") in ("ohlcv_1h", "mark_price_1h", "aggtrades_1h", "metrics_5m", "spot_aggtrades_1h", "spot_ohlcv_1h",
                                     "premium_index_1h", "index_price_1h", "bookdepth_1h"):
            frame = pd.read_parquet(target, columns=[ref.get("timestamp_column", "timestamp")] if ref.get("input_kind") != "metrics_5m" else ["create_time"])
            stamps = pd.to_datetime(frame.iloc[:, 0], utc=True)
            starts.append(stamps.min().ceil("h") + pd.Timedelta(days=1))
            ends.append(stamps.max().floor("h") - pd.Timedelta(hours=1))
    start, end = max(starts), min(ends)
    value["scope"]["start"], value["scope"]["end"] = start.isoformat(), end.isoformat()
    return value, start, end


def replay_rebased(experiment):
    from research.execution.registered_inputs import verify_registered_inputs
    from research.execution.rule_execution import prepare, run_raw
    from research.execution.economic_backtrader import SUBBAR_STOP_MODEL
    import pandas as pd
    registration = json.loads((ROOT / "analysis/research_protocol/registrations" / experiment / "registration.json").read_text(encoding="utf-8"))
    plan = registration["plan"]
    row = dict(experiment=experiment, candidate_id=plan.get("candidate_id"), registered_scope=[plan["scope"]["start"], plan["scope"]["end"]])
    try:
        rebased, start, end = _rebased_plan(plan)
        row["rebased_scope"] = [start.isoformat(), end.isoformat()]
        inputs = verify_registered_inputs(ROOT, [r for r in rebased["inputs"] if r.get("role") != "code"])
        program, raw, clocks, marks, events, rules, observed = prepare(rebased, inputs)
        profile = json.loads(inputs.require(next(r for r in rebased["inputs"]
                                                 if r.get("path") == rebased["execution"]["profile_artifact"]["path"])).verified_bytes)
        diagnostic = dict(_diagnostic_profile(profile), stop_fill_model=SUBBAR_STOP_MODEL)
        if diagnostic.get("portfolio_start") is not None:
            diagnostic["portfolio_start"] = None
        engine, _, _ = run_raw(program, raw, clocks, marks, events, diagnostic, dict(filters=rules if not (isinstance(rules, dict) and "stop_subbars" in rules) else rules["filters"], stop_subbars=_subbars(raw)))
        trades = engine["trades"]
        seen = pd.Timestamp(SEEN_FROM) if pd.Timestamp(plan["scope"]["start"]) >= pd.Timestamp(SEEN_FROM) - pd.Timedelta(days=1) else pd.Timestamp(plan["scope"]["start"])
        def segment(rows):
            wins = sum(t["net_return_bps"] for t in rows if t["net_return_bps"] > 0)
            losses = -sum(t["net_return_bps"] for t in rows if t["net_return_bps"] < 0)
            values = [t["net_return_bps"] for t in rows]
            mean = sum(values) / len(values) if values else None
            sd = math.sqrt(sum((v - mean) ** 2 for v in values) / (len(values) - 1)) if len(values) > 1 else None
            return dict(trades=len(rows), net_bps=round(sum(values), 2), mean_net_bps=round(mean, 3) if rows else None,
                        sd_net_bps=round(sd, 3) if sd is not None else None,
                        t=round(mean / (sd / math.sqrt(len(values))), 3) if sd else None,
                        net_usdt=round(sum(t["net_pnl_usdt"] for t in rows), 4), pf=round(wins / losses, 4) if losses > 0 else None)
        when = lambda t: pd.Timestamp(t.get("signal_available_at") or t["entry_time"])
        row["unseen_before_registration"] = segment([t for t in trades if when(t) < seen])
        row["registered_window"] = segment([t for t in trades if when(t) >= seen])
        row["all"] = dict(segment(trades), max_dd_pct=round(max(r["drawdown_pct"] for r in engine["wallet_timeline"]), 3))
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
    return row


def replay(experiment):
    import copy
    import pandas as pd
    from research.execution.registered_inputs import verify_registered_inputs
    from research.execution.rule_execution import prepare, run_raw
    from research.execution.economic_backtrader import SUBBAR_STOP_MODEL
    registration = json.loads((ROOT / "analysis/research_protocol/registrations" / experiment / "registration.json").read_text(encoding="utf-8"))
    plan = registration["plan"]
    row = dict(experiment=experiment, candidate_id=plan.get("candidate_id"))
    try:
        inputs = verify_registered_inputs(ROOT, [r for r in plan["inputs"] if r.get("role") != "code"])
        program, raw, clocks, marks, events, rules, observed = prepare(plan, inputs)
        profile = json.loads(inputs.require(next(r for r in plan["inputs"]
                                                 if r.get("path") == plan["execution"]["profile_artifact"]["path"])).verified_bytes)
        row["registered_stop_model"] = profile["stop_fill_model"]
        engine, _, _ = run_raw(program, raw, clocks, marks, events, profile, rules)
        row["current_engine"] = _metrics(engine, plan)
    except Exception as exc:  # a registration this replay cannot reproduce is recorded, not hidden
        row["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
        return row
    if profile["stop_fill_model"] != SUBBAR_STOP_MODEL:
        try:
            diagnostic = _diagnostic_profile(profile)
            pairs = _subbars(raw)
            patched_raw, patched_marks, replaced = _consistent_hours(raw, marks, pairs)
            row["hours_replaced_from_5m"] = replaced
            engine, _, _ = run_raw(program, patched_raw, clocks, patched_marks, events, diagnostic, rules)
            row["snapshot_hourly_stops"] = _metrics(engine, plan)
            delayed = dict(diagnostic, stop_fill_model=SUBBAR_STOP_MODEL)
            engine, _, _ = run_raw(program, patched_raw, clocks, patched_marks, events, delayed, dict(filters=rules, stop_subbars=pairs))
            row["delayed_5m_stops"] = _metrics(engine, plan)
        except Exception as exc:
            row["delayed_5m_error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--only", nargs="*", default=None)
    parser.add_argument("--rebased", action="store_true", help="apply each program to the refreshed snapshot over its full coverage with 5m stops")
    args = parser.parse_args()
    store = ROOT / "analysis/research_protocol/registrations"
    experiments = []
    for path in sorted(store.glob("*/registration.json")):
        try:
            plan = json.loads(path.read_text(encoding="utf-8"))["plan"]
        except Exception:
            continue
        if plan.get("execution", {}).get("adapter") != "declarative_shared_engine_v1":
            continue
        if args.only and not any(path.parent.name.startswith(p) for p in args.only):
            continue
        experiments.append(path.parent.name)
    out = Path(args.out)
    done = set()
    if out.exists():
        done = {json.loads(line)["experiment"] for line in out.read_text(encoding="utf-8").splitlines() if line.strip()}
    todo = [e for e in experiments if e not in done]
    print(f"{len(experiments)} declarative registrations, {len(todo)} to replay", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool, out.open("a", encoding="utf-8") as sink:
        futures = {pool.submit(replay_rebased if args.rebased else replay, e): e for e in todo}
        for count, future in enumerate(as_completed(futures), 1):
            try:
                row = future.result()
            except Exception as exc:
                row = dict(experiment=futures[future], error=f"worker {type(exc).__name__}: {exc}")
            sink.write(json.dumps(row, default=str) + "\n")
            sink.flush()
            print(count, row["experiment"], "ERROR " + row["error"][:120] if "error" in row else
                  (row["all"]["net_usdt"] if args.rebased else row["current_engine"]["net_usdt"]), flush=True)


if __name__ == "__main__":
    main()
