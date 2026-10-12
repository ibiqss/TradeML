"""Synchronous risk audit of explicit sized fills on a complete mark grid.

Not an order simulator: input fills/quantities must come from execution replay.
No MAE substitution, future PnL in sizing, forward fill, or negative-wallet clip.
An adverse mark through an open stop is reported as STOP_BREACH; it never creates
a synthetic exit fill.
Cross-margin maintenance rates are explicit model inputs, not exchange proof.
"""
from __future__ import annotations

import math
from datetime import datetime, timezone
from numbers import Real
import pandas as pd


def replay_sized_fills(trades, marks, funding, *, initial_equity, maintenance_rates, expected_funding_events,
                       max_dd_pct=20., max_margin_pct=85., global_risk_pct=20.,
                       symbol_risk_pct=10., direction_risk_pct=15., frequency="5min",
                       max_gross_exposure_pct=None, max_maintenance_utilization_pct=None,
                       max_funding_debit_pct=None):
    def finite_number(value):
        return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(float(value))

    def utc_timestamp(value, label):
        try:
            stamp = pd.Timestamp(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{label} must be a timezone-aware UTC timestamp") from exc
        if pd.isna(stamp) or stamp.tzinfo is None:
            raise ValueError(f"{label} must be a timezone-aware UTC timestamp")
        return stamp.tz_convert("UTC")

    if not isinstance(frequency, str) or not frequency.strip():
        raise ValueError("valid registered mark frequency required")
    if not finite_number(initial_equity) or initial_equity <= 0:
        raise ValueError("positive initial equity required")
    for limit in (max_dd_pct, max_margin_pct, global_risk_pct, symbol_risk_pct, direction_risk_pct):
        if not finite_number(limit) or not 0 < limit <= 100:
            raise ValueError("invalid risk limit")
    # These controls are optional only for backwards compatibility. Governance
    # callers should pass their preregistered values explicitly.
    for limit in (max_gross_exposure_pct, max_maintenance_utilization_pct, max_funding_debit_pct):
        if limit is not None and (not finite_number(limit) or limit < 0):
            raise ValueError("invalid portfolio exposure/funding limit")
    if (
        not isinstance(marks, pd.DataFrame)
        or marks.empty
        or not isinstance(marks.index, pd.DatetimeIndex)
        or marks.index.tz is None
        or str(marks.index.tz) != "UTC"
        or not marks.columns.is_unique
        or any(not isinstance(symbol, str) or not symbol.strip() for symbol in marks.columns)
        or not marks.index.is_unique
        or not marks.index.is_monotonic_increasing
    ):
        raise ValueError("complete sorted UTC marks with unique symbol columns required")
    try:
        expected = pd.date_range(marks.index[0], marks.index[-1], freq=frequency)
    except (TypeError, ValueError) as exc:
        raise ValueError("valid registered mark frequency required") from exc
    mark_values = marks.to_numpy()
    if not expected.equals(marks.index) or any(
        not finite_number(value) or float(value) <= 0.0
        for value in mark_values.flat
    ):
        raise ValueError("NON_COMPARABLE: missing/non-finite mark grid")
    by_id, entries, exits, cashflows = {}, {}, {}, {}
    for source in trades:
        t = dict(source)
        identity = t.get("trade_id")
        if not isinstance(identity, str) or not identity.strip():
            raise ValueError("non-empty text trade_id required")
        if identity in by_id or t["side"] not in {"LONG", "SHORT"}:
            raise ValueError("duplicate trade/invalid side")
        for key in ("entry_price", "exit_price", "quantity", "leverage", "stop_price"):
            if not finite_number(t.get(key)) or t[key] <= 0:
                raise ValueError("invalid sized fill")
        for key in ("entry_fee_usd", "exit_fee_usd", "close_cost_reserve_usd"):
            if not finite_number(t.get(key)) or t[key] < 0:
                raise ValueError("explicit nonnegative costs required")
        a = utc_timestamp(t.get("entry_time"), "entry_time")
        b = utc_timestamp(t.get("exit_time"), "exit_time")
        if a not in marks.index or b not in marks.index or not a < b:
            raise ValueError("NON_COMPARABLE: fills require exact ordered mark timestamps")
        symbol = t["symbol"]
        if (
            symbol not in marks
            or symbol not in maintenance_rates
            or not finite_number(maintenance_rates[symbol])
            or not 0 < maintenance_rates[symbol] < 1
        ):
            raise ValueError("mark/maintenance model missing")
        t["direction"] = 1 if t["side"] == "LONG" else -1
        if t["direction"] * (t["entry_price"] - t["stop_price"]) <= 0:
            raise ValueError("initial stop must be adverse to entry")
        by_id[identity] = t
        entries.setdefault(a, []).append(identity)
        exits.setdefault(b, []).append(identity)
    actual_funding_keys = [
        (e.get("trade_id"), utc_timestamp(e.get("time"), "funding time"))
        for e in funding
        if isinstance(e, dict)
    ]
    expected_funding_keys = [
        (e.get("trade_id"), utc_timestamp(e.get("time"), "expected funding time"))
        for e in expected_funding_events
        if isinstance(e, dict)
    ]
    if len(actual_funding_keys) != len(funding) or len(expected_funding_keys) != len(expected_funding_events):
        raise ValueError("funding events must be typed mappings")
    if len(set(actual_funding_keys)) != len(actual_funding_keys) or len(set(expected_funding_keys)) != len(expected_funding_keys) or set(actual_funding_keys) != set(expected_funding_keys):
        raise ValueError("NON_COMPARABLE: funding coverage mismatch/duplicate")
    for event in funding:
        identity, stamp = event["trade_id"], utc_timestamp(event["time"], "funding time")
        if identity not in by_id or stamp not in marks.index or not finite_number(event.get("cash_delta_usd")):
            raise ValueError("invalid funding event")
        t = by_id[identity]
        if not utc_timestamp(t["entry_time"], "entry_time") < stamp <= utc_timestamp(t["exit_time"], "exit_time"):
            raise ValueError("funding outside position interval")
        cashflows.setdefault(stamp, []).append(event)
    wallet, peak, max_dd = float(initial_equity), float(initial_equity), 0.
    cumulative_funding_debit = 0.
    opened, event_path, rejected, violations = {}, [], [], []
    stop_breach_keys = set()
    halted = False

    def state(prices):
        unrealized = margin = maintenance = gross_notional = 0.
        risk, symbols, directions = 0., {}, {}
        for t in opened.values():
            price = float(prices[t["symbol"]])
            unrealized += t["direction"] * t["quantity"] * (price - t["entry_price"])
            margin += t["quantity"] * t["entry_price"] / t["leverage"]
            gross_notional += price * t["quantity"]
            maintenance += price * t["quantity"] * maintenance_rates[t["symbol"]]
            # Open risk is the adverse distance from the current mark to the
            # protective stop.  Keep a breached stop as a separate hard
            # violation below; this metric covers only the remaining distance
            # while the stop is still on the adverse side of the mark.
            loss = max(0., t["direction"] * (price - t["stop_price"])) * t["quantity"] + t["close_cost_reserve_usd"]
            risk += loss
            symbols[t["symbol"]] = symbols.get(t["symbol"], 0.) + loss
            directions[t["side"]] = directions.get(t["side"], 0.) + loss
        return wallet + unrealized, margin, maintenance, gross_notional, risk, symbols, directions

    def mark(stamp, prices, stage):
        nonlocal peak, max_dd, halted
        equity, margin, maintenance, gross_notional, risk, symbols, directions = state(prices)
        peak = max(peak, equity)
        dd = (peak - equity) / peak * 100.
        exposure_pct = (margin / equity * 100.0) if equity > 0.0 else 0.0
        gross_exposure_pct = (gross_notional / equity * 100.0) if equity > 0.0 else 0.0
        maintenance_utilization_pct = (maintenance / equity * 100.0) if equity > 0.0 else 0.0
        funding_debit_pct = cumulative_funding_debit / float(initial_equity) * 100.0
        open_risk_pct = (risk / equity * 100.0) if equity > 0.0 else 0.0
        max_dd = max(max_dd, dd)
        problems = []
        stop_breaches = []
        for identity, t in opened.items():
            price = float(prices[t["symbol"]])
            breached = (
                t["side"] == "LONG" and price <= t["stop_price"]
            ) or (
                t["side"] == "SHORT" and price >= t["stop_price"]
            )
            if breached and (identity, stamp) not in stop_breach_keys:
                stop_breach_keys.add((identity, stamp))
                stop_breaches.append(
                    {
                        "trade_id": identity,
                        "symbol": t["symbol"],
                        "side": t["side"],
                        "mark_price": price,
                        "stop_price": t["stop_price"],
                    }
                )
        if stop_breaches:
            problems.append("STOP_BREACH")
        if equity <= 0 or (opened and equity <= maintenance):
            problems.append("MAINTENANCE_OR_INSOLVENCY")
        if dd > max_dd_pct:
            problems.append("DRAWDOWN_CAP")
        if margin > max(equity, 0.) * max_margin_pct / 100.:
            problems.append("MARGIN_CAP")
        if max_gross_exposure_pct is not None and gross_exposure_pct > max_gross_exposure_pct:
            problems.append("GROSS_EXPOSURE_CAP")
        if max_maintenance_utilization_pct is not None and maintenance_utilization_pct > max_maintenance_utilization_pct:
            problems.append("MAINTENANCE_UTILIZATION_CAP")
        if max_funding_debit_pct is not None and funding_debit_pct > max_funding_debit_pct:
            problems.append("FUNDING_DEBIT_CAP")
        if risk > max(equity, 0.) * global_risk_pct / 100. or any(v > max(equity, 0.) * symbol_risk_pct / 100. for v in symbols.values()) or any(v > max(equity, 0.) * direction_risk_pct / 100. for v in directions.values()):
            problems.append("OPEN_RISK_CAP")
        if problems:
            halted = True
            violation = dict(time=stamp.isoformat(), stage=stage, reasons=problems)
            if stop_breaches:
                violation["reason"] = "STOP_BREACH"
                violation["trade_ids"] = [item["trade_id"] for item in stop_breaches]
                violation["stop_breaches"] = stop_breaches
                if len(stop_breaches) == 1:
                    violation.update(
                        {
                            "trade_id": stop_breaches[0]["trade_id"],
                            "mark_price": stop_breaches[0]["mark_price"],
                            "stop_price": stop_breaches[0]["stop_price"],
                        }
                    )
            violations.append(violation)
        position_marks = [
            {
                "trade_id": identity,
                "symbol": opened[identity]["symbol"],
                "side": opened[identity]["side"],
                "quantity": float(opened[identity]["quantity"]),
                "mark_price": float(prices[opened[identity]["symbol"]]),
            }
            for identity in sorted(opened)
        ]
        event_path.append(
            dict(
                time=stamp.isoformat(),
                stage=stage,
                wallet=wallet,
                equity=equity,
                margin=margin,
                maintenance=maintenance,
                open_risk=risk,
                drawdown_pct=dd,
                exposure_pct=exposure_pct,
                gross_exposure_pct=gross_exposure_pct,
                maintenance_utilization_pct=maintenance_utilization_pct,
                cumulative_funding_debit_pct=funding_debit_pct,
                open_risk_pct=open_risk_pct,
                open_positions=len(opened),
                position_marks=position_marks,
            )
        )

    for stamp, prices in marks.iterrows():
        for event in cashflows.get(stamp, []):
            if event["trade_id"] in opened:
                wallet += event["cash_delta_usd"]
                if event["cash_delta_usd"] < 0.0:
                    cumulative_funding_debit += -event["cash_delta_usd"]
        mark(stamp, prices, "pre_exit")
        for identity in exits.get(stamp, []):
            if identity in opened:
                t = opened.pop(identity)
                wallet += t["direction"] * t["quantity"] * (t["exit_price"] - t["entry_price"]) - t["exit_fee_usd"]
        mark(stamp, prices, "post_exit")
        for identity in sorted(entries.get(stamp, [])):
            t = by_id[identity]
            if halted or any(p["candidate_id"] == t["candidate_id"] and p["symbol"] == t["symbol"] for p in opened.values()):
                rejected.append(dict(trade_id=identity, reason="HALTED_OR_DUPLICATE_SLEEVE_SYMBOL"))
                continue
            # Evaluate requested size against currently marked equity only.
            opened[identity] = t
            wallet -= t["entry_fee_usd"]
            eq, margin, _, _, risk, syms, dirs = state(prices)
            valid = eq > 0 and margin <= eq * max_margin_pct / 100. and risk <= eq * global_risk_pct / 100. and all(v <= eq * symbol_risk_pct / 100. for v in syms.values()) and all(v <= eq * direction_risk_pct / 100. for v in dirs.values())
            if not valid:
                opened.pop(identity)
                wallet += t["entry_fee_usd"]
                rejected.append(dict(trade_id=identity, reason="SIZE_EXCEEDS_CURRENT_CAP"))
            mark(stamp, prices, "post_entry")
    final_equity, _, _, _, _, _, _ = state(marks.iloc[-1])
    # The detailed event path intentionally retains lifecycle stages, while
    # consumers of a bar-level MTM gate need exactly one post-event valuation
    # per mark timestamp.  The final stage is the canonical bar valuation
    # after funding, exits, and entries have been applied.
    canonical_path = []
    for stamp in marks.index:
        candidates = [row for row in event_path if row["time"] == stamp.isoformat()]
        if not candidates:
            raise RuntimeError("mark grid did not produce a canonical valuation")
        canonical_path.append(candidates[-1])
    bar_end_peak = float(canonical_path[0]["equity"])
    max_bar_end_drawdown_pct = 0.0
    for row in canonical_path:
        equity = float(row["equity"])
        bar_end_peak = max(bar_end_peak, equity)
        if bar_end_peak > 0.0:
            max_bar_end_drawdown_pct = max(
                max_bar_end_drawdown_pct,
                (bar_end_peak - equity) / bar_end_peak * 100.0,
            )
    max_event_metric = lambda field: max(row[field] for row in event_path)
    return dict(method="synchronous_mark_to_market_overlap", status="FAIL" if violations or rejected else "PASS",
                initial_equity=initial_equity, final_equity=final_equity, realized_pnl_usd=wallet - initial_equity,
                max_drawdown_pct=max_dd, max_bar_end_drawdown_pct=max_bar_end_drawdown_pct,
                path=canonical_path, event_path=event_path,
                max_margin_pct=max_event_metric("exposure_pct"),
                max_gross_exposure_pct=max_event_metric("gross_exposure_pct"),
                max_maintenance_utilization_pct=max_event_metric("maintenance_utilization_pct"),
                max_funding_debit_pct=max_event_metric("cumulative_funding_debit_pct"),
                max_open_risk_pct=max_event_metric("open_risk_pct"),
                rejected=rejected, violations=violations,
                stop_breaches=[violation for violation in violations if "STOP_BREACH" in violation["reasons"]],
                fail_closed=bool(violations or rejected),
                mark_frequency=frequency,
                scope="sized_fill_risk_audit_not_order_fill_or_exchange_liquidation_validation",
                risk_model="explicit_cross_margin_maintenance_rates", live_eligibility="BLOCKED")


def bootstrap_mtm_path(report, *, runs=10000, seed=42, block_days=7, max_dd_pct=20.):
    """Resample whole calendar blocks of the JOINT marked portfolio path.

    Preserves within-block drawdowns and simultaneous symbol movements. This
    is conditional on the executed policy; it does NOT refit/resimulate orders
    at block boundaries and cannot prove exchange execution or capacity.
    """
    import numpy as np
    if (
        type(runs) is not int
        or runs < 1
        or type(block_days) is not int
        or block_days < 1
        or type(seed) is not int
        or not math.isfinite(max_dd_pct)
        or not 0.0 <= max_dd_pct <= 100.0
    ):
        raise ValueError("positive integer runs/block_days and valid drawdown limit required")
    if report.get("method") != "synchronous_mark_to_market_overlap" or report.get("status") != "PASS":
        raise ValueError("successful synchronized replay required")
    mark_frequency = report.get("mark_frequency")
    if not isinstance(mark_frequency, str) or not mark_frequency.strip():
        raise ValueError("registered mark frequency missing from portfolio replay")
    path = report.get("path")
    if not isinstance(path, list) or len(path) < 2 or any(not isinstance(row, dict) for row in path):
        raise ValueError("non-empty persisted MTM path required")
    frame = pd.DataFrame(path)
    raw_stamps = [row.get("time", row.get("timestamp")) for row in path]
    parsed_stamps = []
    for index, value in enumerate(raw_stamps):
        if not isinstance(value, str):
            raise ValueError(f"MTM path timestamp {index} must be an ISO-8601 string")
        try:
            stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except (TypeError, ValueError) as exc:
            raise ValueError("MTM path timestamps must be valid ISO-8601 values") from exc
        if stamp.tzinfo is None:
            raise ValueError("MTM path timestamps require an explicit timezone")
        parsed_stamps.append(stamp.astimezone(timezone.utc))
    stamps = pd.DatetimeIndex(parsed_stamps)
    equity = pd.to_numeric(frame["equity"], errors="coerce").to_numpy(dtype=float)
    initial = float(report["initial_equity"])
    if not math.isfinite(initial) or initial <= 0:
        raise ValueError("positive initial equity required")
    if stamps.isna().any() or not stamps.is_unique or not stamps.is_monotonic_increasing:
        raise ValueError("MTM path timestamps must be unique, sorted, and timezone-aware")
    try:
        expected_stamps = pd.date_range(stamps[0], stamps[-1], freq=mark_frequency)
    except (TypeError, ValueError) as exc:
        raise ValueError("portfolio replay mark frequency is invalid") from exc
    if not expected_stamps.equals(stamps):
        raise ValueError("MTM path does not match its registered complete mark frequency")
    if not np.isfinite(equity).all() or (equity <= 0).any() or not math.isclose(equity[0], initial, rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError("insolvent/non-finite equity path")
    # The first persisted point is the origin, not a 1.0 return belonging to
    # the first calendar block.  Sampling it used to shift block boundaries
    # and manufacture drawdown/terminal results.
    returns = equity[1:] / equity[:-1]
    if not np.isfinite(returns).all() or (returns <= 0).any():
        raise ValueError("MTM path contains invalid equity returns")
    day = (stamps.as_unit("ns").asi8 - stamps[0].value) // pd.Timedelta("1D").value
    day = day.astype("int64")
    # Only complete 24-hour blocks are eligible for resampling.  A path that
    # ends halfway through its final day must not contribute a shorter block
    # whose terminal loss is then overrepresented in the bootstrap.
    days = int((stamps[-1].value - stamps[0].value) // pd.Timedelta("1D").value)
    if days < block_days * 2:
        return {"status": "NOT_VALIDATED", "reason": "fewer than two calendar blocks", "runs": 0}
    # Attribute each interval to the calendar day in which it starts.  This
    # keeps a midnight-aligned half-day path at two returns per day without
    # inventing a synthetic 1.0 return for the origin point.
    return_day = day[:-1]
    usable = return_day < days
    returns = returns[usable]
    return_day = return_day[usable]
    if set(return_day.tolist()) != set(range(days)):
        raise ValueError("MTM path has a calendar day without a persisted return")
    blocks = [returns[(return_day >= start) & (return_day < start + block_days)] for start in range(days - block_days + 1)]
    if any(len(block) == 0 for block in blocks):
        raise ValueError("MTM path contains an empty calendar block")
    rng = np.random.default_rng(seed)
    terminals, drawdowns = [], []
    for _ in range(runs):
        selected = rng.integers(0, len(blocks), size=math.ceil(days / block_days))
        sampled = []
        remaining = days
        for index in selected:
            count = min(remaining, block_days)
            sampled.append(returns[(return_day >= index) & (return_day < index + count)])
            remaining -= count
        curve = np.concatenate(([initial], initial * np.cumprod(np.concatenate(sampled))))
        if not np.isfinite(curve).all():
            raise ValueError("bootstrap numeric overflow")
        peaks = np.maximum.accumulate(curve)
        terminals.append(curve[-1])
        drawdowns.append(float(np.max((peaks - curve) / peaks) * 100.))
    p05, dd95 = float(np.percentile(terminals, 5)), float(np.percentile(drawdowns, 95))
    return dict(method="calendar_block_path_preserving", status="PASS" if p05 > initial and dd95 <= max_dd_pct else "FAIL",
                terminal_equity_p05=p05, drawdown_p95=dd95, runs=runs, seed=seed, block_days=block_days,
                scope="conditional_joint_equity_path_not_policy_resimulation")
